"""Gold-page input ablation: mocked HTTP, real rendering/extraction/scoring, no GPUs."""
import base64
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import httpx
from PIL import Image

DIRECT = Path(__file__).resolve().parents[1] / 'evaluations/direct_qa'
sys.path.insert(0, str(DIRECT))
import run_answerable
import run_replicas
from run_gold_agent_reasoner import compare
from evidence_input import EvidenceInput
from agent import reasoner, scoring
from agent_reasoner_eval import Client

evaluation = run_replicas.evaluation


class GoldEvidenceInputs(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / 'images' / 'doc'
        self.images.mkdir(parents=True)
        self.crops = self.root / 'crops' / 'doc'
        self.crops.mkdir(parents=True)
        self.rows = []
        for i in range(3):
            Image.new('RGB', (64, 64), ['red', 'green', 'blue'][i]).save(self.images / f'page_{i}.png')
            Image.new('RGB', (96, 64), ['yellow', 'black', 'white'][i]).save(self.crops / f'page_{i}.png_b7.jpg')
            self.rows.append({'image_path': f'/old/server/images/doc/page_{i}.png', 'blocks': [
                {'block_id': 7, 'label': 'table', 'content': f'ONLY_PAGE_{i}_OCR'},
                {'block_id': 8, 'label': 'text', 'content': f'PAGE_{i}_WITHOUT_CROP'}]})
        self.blocks = self.root / 'blocks.jsonl'
        self.write_blocks()
        self.paths = (self.images / 'page_0.png', self.images / 'page_2.png')
        self.case = {'doc_id': 'doc.pdf', 'question': 'What is the color?', 'answer': 'red',
                     'answer_format': 'Str', 'evidence_pages': '[1, 3]',
                     'evidence_sources': "['Table']", 'doc_type': 'Academic paper',
                     'input_page_indices': [0, 2]}
        self.input = self.root / 'samples.json'
        self.input.write_text(json.dumps([self.case]))
        self.output = self.root / 'result.json'
        self.model = self.root / 'model'
        self.model.mkdir()
        (self.model / 'config.json').write_text(json.dumps({'max_position_embeddings': 262144}))

    def write_blocks(self):
        self.blocks.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))

    def args(self):
        return ['--input', str(self.input), '--images-dir', str(self.images.parent),
                '--output', str(self.output), '--evidence-ocr-crops', '--blocks', str(self.blocks),
                '--crop-root', str(self.crops.parent), '--native-resolution', '--max-model-len', '262144']

    def execute(self, args, responses=('red', 'Extracted answer: red\nAnswer format: String')):
        replies = [Mock(ok=True, status_code=200, json=Mock(return_value={
            'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 5}})) for text in responses]
        with patch.object(evaluation.requests, 'Session') as session, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            session.return_value.post.side_effect = replies
            code = evaluation.main(args)
            bodies = [call.kwargs['json'] for call in session.return_value.post.call_args_list]
        return code, bodies

    def test_wire_input_contains_only_gold_pages_and_matches_reasoner_renderer(self):
        provider = EvidenceInput([self.paths], self.blocks, self.crops.parent)
        code, bodies = self.execute(self.args())
        self.assertEqual(code, 0)
        generation, extraction = bodies
        content = generation['messages'][0]['content']
        self.assertEqual(content[0], {'type': 'text', 'text': evaluation.INSTRUCTION})
        self.assertEqual(content[1:-1], provider.content(self.paths))
        self.assertEqual(content[-1]['text'], 'Question: ' + self.case['question'])
        text = '\n'.join(p['text'] for p in content if p['type'] == 'text')
        self.assertIn('ONLY_PAGE_0_OCR', text)
        self.assertIn('ONLY_PAGE_2_OCR', text)
        self.assertNotIn('ONLY_PAGE_1_OCR', text)
        image_urls = [p['image_url']['url'] for p in content if p['type'] == 'image_url']
        expected = [p.read_bytes() for p in provider.image_paths(self.paths)]
        self.assertEqual([base64.b64decode(url.split(',', 1)[1]) for url in image_urls], expected)
        self.assertEqual(len(image_urls), 4)
        self.assertIn('data:image/jpeg;', image_urls[1])
        prompt = evaluation.EXTRACTION_PROMPT_PATH.read_text(encoding='utf-8')
        self.assertEqual(extraction['messages'], [{'role': 'user', 'content': prompt},
            {'role': 'assistant', 'content': '\n\nQuestion:What is the color?\nAnalysis:red\n'}])
        for body in bodies:
            self.assertEqual(body['temperature'], 0)
            self.assertEqual(body['seed'], 0)
            self.assertFalse(body['chat_template_kwargs']['enable_thinking'])
        row = json.loads(self.output.read_text())[0]
        self.assertEqual(row['score'], 1)
        self.assertEqual(row['generation_input']['crop_count'], 2)
        self.assertEqual(row['generation_input']['ocr_block_count'], 4)
        self.assertEqual(row['estimated_visual_tokens'], evaluation.native_page_info(provider.image_paths(self.paths))[0])

    def test_baseline_input_stays_image_only_and_uses_same_prompt(self):
        args = self.args()
        args.remove('--evidence-ocr-crops')
        code, bodies = self.execute(args)
        self.assertEqual(code, 0)
        content = bodies[0]['messages'][0]['content']
        self.assertEqual(content[0]['text'], evaluation.INSTRUCTION)
        self.assertEqual(sum(p['type'] == 'image_url' for p in content), 2)
        self.assertNotIn('ONLY_PAGE', json.dumps(content))
        self.assertIn('Page 3:', json.dumps(content))

    def run_agent_reasoner(self, *replies, extra_args=()):
        responses = iter(replies)
        bodies = []

        def mock_model(request):
            bodies.append(json.loads(request.content))
            text = next(responses)
            return httpx.Response(200, json={"choices": [
                {"message": {"content": text}, "finish_reason": "stop"}]})

        def client(config, audit):
            return Client(config, audit, transport=httpx.MockTransport(mock_model))

        with (patch("agent_reasoner_eval.Client", side_effect=client),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            code = evaluation.main([*self.args(), "--agent-reasoner-v2", *extra_args])
        return code, bodies, json.loads(self.output.read_text())[0]

    def test_agent_reasoner_shares_gold_input_and_resumes_at_extraction(self):
        provider = EvidenceInput([self.paths], self.blocks, self.crops.parent)
        answer = '{"analysis":"The figure is red.","status":"answerable","answer":"red"}'
        code, bodies, row = self.run_agent_reasoner(answer, "missing response fields")
        self.assertEqual(code, 1)
        generation, extraction = bodies
        self.assertEqual(generation["messages"], [
            {"role": "system", "content": reasoner.V2_PROMPT.read_text()},
            {"role": "user", "content": [{"type": "text", "text": "Question: " + self.case["question"]},
                                         *provider.content(self.paths)]},
        ])
        self.assertEqual(extraction["messages"], evaluation.extraction_messages(
            self.case["question"], "The figure is red.\n\nred", scoring.EXTRACT_PROMPT))
        self.assertEqual(row["reasoner_parse_route"], "strict_json")
        self.assertEqual(row["scoring_status"], "error")
        self.assertTrue(Path(row["reasoner_trace"]).is_file())
        code, bodies, row = self.run_agent_reasoner("Extracted answer: red\nAnswer format: String")
        self.assertEqual(code, 0)
        self.assertEqual(bodies, [extraction])
        self.assertEqual(row["score"], 1)

    def test_agent_reasoner_insufficient_and_protocol_fallback_use_agent_routes(self):
        code, bodies, row = self.run_agent_reasoner(
            '{"analysis":"No figure.","status":"insufficient","missing":["Figure color"]}')
        self.assertEqual(code, 0)
        self.assertEqual(len(bodies), 1)
        self.assertEqual(row["status"], "not_answered")
        self.assertEqual(row["reasoner_outcome"], "insufficient")
        self.assertEqual(self.run_agent_reasoner()[1], [])
        self.output = self.root / "fallback.json"
        code, bodies, row = self.run_agent_reasoner("The color is red.",
                                                    "Extracted answer: red\nAnswer format: String")
        self.assertEqual(code, 0)
        self.assertEqual(len(bodies), 2)
        self.assertEqual(row["reasoner_outcome"], "protocol_fallback")
        self.assertEqual(row["scoring_route"], "reasoner_plain_text")
        self.assertEqual(row["score"], 1)

    def test_alternative_reasoner_prompt_changes_only_system_message(self):
        replies = ('{"analysis":"The figure is red.","status":"answerable","answer":"red"}',
                   "Extracted answer: red\nAnswer format: String")
        code, original, _ = self.run_agent_reasoner(*replies)
        self.assertEqual(code, 0)
        self.output = self.root / "alternative.json"
        prompt = self.root / "reasoner_v3.txt"
        prompt.write_text("Use the alternative Reasoner prompt.\n")
        code, alternative, _ = self.run_agent_reasoner(*replies, extra_args=("--reasoner-prompt", str(prompt)))
        self.assertEqual(code, 0)
        self.assertEqual(alternative[0]["messages"][0], {"role": "system", "content": prompt.read_text()})
        original[0]["messages"][0] = alternative[0]["messages"][0]
        self.assertEqual(alternative, original)
        meta = json.loads(self.output.with_suffix(".meta.json").read_text())
        self.assertEqual(meta["generation"]["agent_reasoner_protocol"]["reasoner_prompt"]["path"], str(prompt))

    def test_candidate_prompt_matches_replay_and_resumes(self):
        prompts = DIRECT.parents[1] / "agent/prompts"
        extract = prompts / "extract_v3.txt"
        for version, reply, candidate, support in (
            ("a", '{"analysis":"Color","status":"answerable","answer":"red"}', "red", "Color"),
            ("b", '{"analysis":"Colors","status":"answerable","answer":["red","blue"]}',
             '["red", "blue"]', "Colors"),
            ("c", "The color is red.", "NONE", "The color is red."),
        ):
            self.output = self.root / f"v4{version}.json"
            prompt = prompts / f"reasoner_v4{version}.txt"
            flags = ("--reasoner-prompt", str(prompt), "--candidate-prompt", str(extract))
            code, bodies, row = self.run_agent_reasoner(
                reply, "Extracted answer: red\nAnswer format: String", extra_args=flags)
            self.assertEqual(code, 0)
            self.assertEqual(bodies[0]["messages"][0]["content"], prompt.read_text())
            self.assertEqual(bodies[1]["messages"], [{"role": "user", "content": (
                f"{extract.read_text().rstrip()}\n\nQuestion: {self.case['question']}\n"
                f"Candidate_answer: {candidate}\nSupporting_analysis: {support}")}])
            self.assertEqual(row["scoring_route"], "candidate_first")
            self.assertEqual(row["score"], 1)
            self.assertEqual(self.run_agent_reasoner(extra_args=flags)[1], [])

    def test_pending_only_run_has_no_score_or_paired_delta(self):
        pending = {**self.case, "_sample_index": 0, "benchmark_sample_index": 5, "status": "pending"}
        baseline = {**pending, "status": "complete", "score": 1, "pred": "red",
                    "generation_input": {"page_indices": [0, 2]}}
        output = self.root / "merged.json"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluation.save_json(output, [pending])
            evaluation.report([pending], output)
            compare(self.root, {0: baseline})
        summary = json.loads(output.with_suffix(".summary.json").read_text())
        comparison = json.loads((self.root / "comparison.json").read_text())
        self.assertIsNone(summary["accuracy_percent"])
        self.assertIsNone(comparison["agent_reasoner"]["accuracy"])
        self.assertEqual(comparison["score_changes"], {})
        self.assertIn("未评测", output.with_suffix(".txt").read_text())

        scored_zero = {**pending, "status": "complete", "score": 0.0, "pred": "blue"}
        with contextlib.redirect_stdout(io.StringIO()):
            evaluation.save_json(output, [scored_zero])
            evaluation.report([scored_zero], output)
            compare(self.root, {0: baseline})
        summary = json.loads(output.with_suffix(".summary.json").read_text())
        comparison = json.loads((self.root / "comparison.json").read_text())
        self.assertEqual(summary["accuracy_percent"], 0.0)
        self.assertEqual(comparison["agent_reasoner"]["accuracy"], 0.0)
        self.assertEqual(comparison["score_changes"], {"down": 1})

    def test_thinking_budget_saves_reasoning_for_empty_answer_and_retry(self):
        args = self.args() + ['--enable-thinking', '--thinking-token-budget', '6144']
        usage = {'completion_tokens': 8192}

        def reply(message, finish_reason):
            return Mock(ok=True, status_code=200, json=Mock(return_value={
                'choices': [{'message': message, 'finish_reason': finish_reason}], 'usage': usage,
            }))

        with patch.object(evaluation.requests, 'Session') as session, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            post = session.return_value.post
            post.return_value = reply({'content': None, 'reasoning': 'Partial reasoning'}, 'length')
            self.assertEqual(evaluation.main(args), 1)
            post.assert_called_once()
            row = json.loads(self.output.read_text())[0]
            self.assertEqual(row['status'], 'error')
            self.assertEqual(row['response'], '')
            self.assertEqual(row['generation']['reasoning'], 'Partial reasoning')
            self.assertEqual(row['generation']['finish_reason'], 'length')
            self.assertEqual(row['generation']['usage'], usage)
            summary = json.loads(self.output.with_suffix('.summary.json').read_text())
            self.assertEqual(summary['truncated_answers'], 1)
            post.reset_mock()
            post.side_effect = [
                reply({'content': 'red', 'reasoning_content': 'Recovered reasoning'}, 'stop'),
                reply({'content': 'Extracted answer: red\nAnswer format: String'}, 'stop'),
            ]
            self.assertEqual(evaluation.main(args), 0)
            generation, extraction = [call.kwargs['json'] for call in post.call_args_list]
            self.assertEqual(generation['thinking_token_budget'], 6144)
            self.assertEqual(generation['max_tokens'], 8192)
            self.assertTrue(generation['chat_template_kwargs']['enable_thinking'])
            self.assertNotIn('thinking_token_budget', extraction)
            self.assertFalse(extraction['chat_template_kwargs']['enable_thinking'])
            row = json.loads(self.output.read_text())[0]
            self.assertEqual(row['generation']['reasoning'], 'Recovered reasoning')
            self.assertEqual(row['score'], 1)

    def test_answer_sampling_is_sent_and_recorded_only_for_generation(self):
        sampling = dict(temperature=1.0, top_p=1.0, top_k=40, min_p=0.0,
                        presence_penalty=2.0, repetition_penalty=1.0)
        args = self.args() + evaluation.answer_sampling_cli(sampling)
        code, (generation, extraction) = self.execute(args)
        self.assertEqual(code, 0)
        metadata = json.loads(self.output.with_suffix('.meta.json').read_text())
        for name, value in sampling.items():
            self.assertEqual(generation[name], value)
            self.assertEqual(metadata['generation'][name], value)
            if name != 'temperature':
                self.assertNotIn(name, extraction)
                self.assertNotIn(name, metadata['extraction'])
        self.assertEqual(extraction['temperature'], 0.0)

    def test_replay_keeps_extra_pages_and_validates_payload(self):
        paths = tuple(sorted(self.images.glob('*.png')))
        provider = EvidenceInput([paths], self.blocks, self.crops.parent)
        case = dict(self.case, benchmark_sample_index=42)
        case.pop('input_page_indices')
        agent = self.root / 'agent'
        frozen = agent / 'snapshot/inputs'
        frozen.mkdir(parents=True)
        trace = agent / 'samples/sample_0042/attempt_0001.jsonl'
        trace.parent.mkdir(parents=True)
        (frozen / 'assets.json').write_text(json.dumps({'doc': [
            {'kind': 'page', 'page': i} for i in range(3)]}))
        (agent / 'merged.json').write_text(json.dumps([dict(
            case, _sample_index=42, agent_trace=str(trace), score=0)]))

        def request(sequence, round_number, request_paths, correction=False):
            content = [{'type': 'text', 'text': 'Question: ' + case['question']}]
            for part in provider.content(request_paths):
                if part['type'] == 'image_url':
                    digest = part['image_url']['url'].source['sha256']
                    part = {'type': 'image_url', 'image_url': {'url': f'asset://{digest}.png'}}
                content.append(part)
            messages = [{'role': 'system', 'content': 'Old prompt'}, {'role': 'user', 'content': content}]
            if correction:
                messages.append({'role': 'assistant', 'content': 'Old response'})
            return {'event': 'llm_request', 'role': 'reasoner', 'round': round_number,
                    'sequence': sequence, 'body': {'messages': messages}}

        events = [request(8, 2, paths[:1]), request(11, 3, paths), request(12, 3, paths, True)]
        trace.write_text(''.join(json.dumps(event) + '\n' for event in events))
        with contextlib.redirect_stdout(io.StringIO()):
            selected = run_answerable.reasoner_evidence_cases([case], agent, {
                'schema': 3, 'total': 1, 'fingerprint': 'test'})
        self.assertEqual(selected[0]['input_page_indices'], [0, 1, 2])
        self.assertEqual(selected[0]['reasoner_request']['sequence'], 11)
        self.assertEqual(provider.verify_replay(selected, [paths]), 1)
        self.input.write_text(json.dumps(selected))
        code, bodies = self.execute(self.args())
        self.assertEqual(code, 0)
        self.assertEqual(bodies[0]['messages'][0]['content'][1:-1], provider.content(paths))
        self.assertEqual(json.loads(self.output.read_text())[0]['score'], 1)

        self.rows[1]['blocks'][0]['content'] = 'Changed OCR'
        self.write_blocks()
        changed = EvidenceInput([paths], self.blocks, self.crops.parent)
        with self.assertRaisesRegex(ValueError, 'Evidence differs'):
            changed.verify_replay(selected, [paths])

    def test_rejects_implicit_all_pages_and_truncation(self):
        for mode in ('implicit', 'truncate'):
            with self.subTest(mode=mode):
                case = dict(self.case)
                if mode == 'implicit':
                    case.pop('input_page_indices')
                self.input.write_text(json.dumps([case]))
                args = self.args() + (['--truncate-long-documents'] if mode == 'truncate' else [])
                with self.assertRaises(SystemExit), patch.object(evaluation, 'chat') as chat:
                    with contextlib.redirect_stderr(io.StringIO()):
                        evaluation.main(args)
                chat.assert_not_called()

    def test_missing_selected_ocr_fails_but_missing_crop_is_allowed(self):
        self.rows.pop()
        self.write_blocks()
        with self.assertRaisesRegex(ValueError, 'Missing OCR'):
            EvidenceInput([self.paths], self.blocks, self.crops.parent)
        (self.crops / 'page_0.png_b7.jpg').unlink()
        provider = EvidenceInput([(self.paths[0],)], self.blocks, self.crops.parent)
        self.assertEqual(provider.image_paths((self.paths[0],)), (self.paths[0],))

    def test_large_crops_follow_processor_pixel_cap_without_changing_full_pages(self):
        Image.new('RGB', (640, 640)).save(self.crops / 'page_0.png_b7.jpg')
        provider = EvidenceInput([self.paths], self.blocks, self.crops.parent)
        tokens, largest_page = evaluation.input_image_info(self.paths, provider, 65536)
        self.assertEqual(tokens, 8 + 64 + 6)
        self.assertEqual(largest_page, 4096)
        code, bodies = self.execute(self.args() + ['--dry-run', '--max-pixels', '65536'])
        self.assertEqual(code, 0)
        self.assertEqual(bodies, [])
        self.assertFalse(self.output.exists())

    def test_context_overflow_records_failure_without_dropping_crops(self):
        code, bodies = self.execute(self.args() + ['--max-tokens', '8', '--max-model-len', '27'])
        self.assertEqual(code, 1)
        self.assertEqual(bodies, [])
        row = json.loads(self.output.read_text())[0]
        self.assertEqual(row['status'], 'error')
        self.assertEqual(row['generation_input']['image_count'], 4)
        self.assertNotIn('input_truncation', row)

    def test_resume_rejects_changed_mode_ocr_and_crops(self):
        self.execute(self.args())
        variants = ['mode', 'ocr', 'crop']
        for variant in variants:
            with self.subTest(variant=variant):
                args = self.args()
                original = self.blocks.read_bytes()
                crop = self.crops / 'page_0.png_b7.jpg'
                crop_stat = crop.stat()
                if variant == 'mode':
                    args.remove('--evidence-ocr-crops')
                elif variant == 'ocr':
                    self.blocks.write_bytes(original + b'\n')
                else:
                    import os
                    os.utime(crop, ns=(crop_stat.st_atime_ns, crop_stat.st_mtime_ns + 1000000))
                with self.assertRaises(SystemExit), patch.object(evaluation, 'chat') as chat:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        evaluation.main(args)
                chat.assert_not_called()
                self.blocks.write_bytes(original)

    def test_limit_expansion_preserves_provenance_and_completed_answers(self):
        self.input.write_text(json.dumps([self.case, dict(self.case, question='Second?', input_page_indices=[1])]))
        self.assertEqual(self.execute(self.args() + ['--limit', '1'])[0], 0)
        code, bodies = self.execute(self.args())
        self.assertEqual(code, 0)
        self.assertEqual(len(bodies), 2)
        self.assertIn('ONLY_PAGE_1_OCR', json.dumps(bodies[0]))

    def test_same_document_allows_48_in_flight_without_pdf_scheduling(self):
        prompts = DIRECT.parents[1] / "agent/prompts"
        self.input.write_text(json.dumps([dict(self.case, question=f"Color {i}?") for i in range(48)]))
        # Hold every generation response until all questions have reached the mock endpoint.
        barrier = threading.Barrier(48, timeout=20)

        def mock_model(request):
            messages = json.loads(request.content)["messages"]
            if messages[0]["role"] == "system":
                barrier.wait()
                text = '{"analysis":"Color","status":"answerable","answer":"red"}'
            else:
                text = "Extracted answer: red\nAnswer format: String"
            return httpx.Response(200, json={"choices": [
                {"message": {"content": text}, "finish_reason": "stop"}]})

        def client(config, audit):
            config = dict(config, request_attempts=1)
            return Client(config, audit, transport=httpx.MockTransport(mock_model))

        with (patch("agent_reasoner_eval.Client", side_effect=client),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            code = evaluation.main([*self.args(), "--agent-reasoner-v2",
                                    "--reasoner-prompt", str(prompts / "reasoner_v5a.txt"),
                                    "--candidate-prompt", str(prompts / "extract_v3.txt"),
                                    "--shard-strategy", "document", "--no-document-scheduling",
                                    "--no-document-warmup", "--concurrency", "48"])
        self.assertEqual(code, 0)
        self.assertEqual([r["score"] for r in json.loads(self.output.read_text())], [1] * 48)

    def test_replica_dry_run_forwards_mode_to_every_worker(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = run_replicas.main(['--input', str(self.input), '--images-dir', str(self.images.parent),
                '--model-path', str(self.model), '--output-dir', str(self.root / 'replicas'),
                '--gpu-ids', '0,1', '--no-truncate-long-documents', '--evidence-ocr-crops',
                '--blocks', str(self.blocks), '--crop-root', str(self.crops.parent), '--dry-run'])
        self.assertEqual(code, 0)
        for flag in ('--evidence-ocr-crops', '--blocks ', '--crop-root '):
            self.assertEqual(out.getvalue().count(flag), 2)
        self.assertIn('4 张图片', out.getvalue())
        self.assertFalse((self.root / 'replicas').exists())

    def test_doclens_sampler_defaults_to_native_and_respects_override(self):
        flag = 'VLLM_USE_FLASHINFER_SAMPLER'
        for override in (None, '1'):
            out = io.StringIO()
            with self.subTest(override=override), patch.dict(run_replicas.os.environ), contextlib.redirect_stdout(out):
                run_replicas.os.environ.pop(flag, None)
                if override is not None:
                    run_replicas.os.environ[flag] = override
                code = run_replicas.main([
                    '--input', str(self.input), '--images-dir', str(self.images.parent),
                    '--model-path', str(self.model), '--output-dir', str(self.root / 'doclens'),
                    '--gpu-ids', '5,6', '--no-truncate-long-documents', '--evidence-ocr-crops',
                    '--doclens-input', '--blocks', str(self.blocks), '--crop-root', str(self.crops.parent),
                    '--dry-run'])
                self.assertEqual(code, 0)
                self.assertEqual(out.getvalue().splitlines().count(f"{flag}={override or '0'}"), 2)

    def test_answerable_runner_selects_gold_and_forwards_agent_assets(self):
        agent = self.root / 'agent'
        inputs = agent / 'snapshot/inputs'
        inputs.mkdir(parents=True)
        cases = [dict(self.case, _sample_index=9),
                 dict(self.case, _sample_index=10, answer='Not answerable'),
                 dict(self.case, _sample_index=11, evidence_pages='[]')]
        for case in cases:
            case.pop('input_page_indices')
        (inputs / 'cases.json').write_text(json.dumps(cases))
        (inputs / 'assets.json').write_text(json.dumps({'doc': [{'kind': 'page', 'page': i} for i in range(3)]}))
        (agent / 'run_config.json').write_text(json.dumps({'config': {
            'model_path': str(self.model), 'images_dir': str(self.images.parent),
            'blocks': str(self.blocks), 'crop_root': str(self.crops.parent)}}))
        def replicas(args):
            self.assertIn('--evidence-ocr-crops', args)
            self.assertIn('--no-truncate-long-documents', args)
            self.assertIn(str(self.blocks), args)
            selected = json.loads(Path(args[args.index('--input') + 1]).read_text())
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]['benchmark_sample_index'], 9)
            self.assertEqual(selected[0]['input_page_indices'], [0, 2])
            return 0
        with patch.object(run_replicas, 'main', side_effect=replicas), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_answerable.main(['--gold-evidence-ocr-crops', '--agent-dir', str(agent),
                '--output-dir', str(self.root / 'newrun'), '--dry-run']), 0)
        self.assertFalse((self.root / 'newrun').exists())


if __name__ == '__main__':
    unittest.main()
