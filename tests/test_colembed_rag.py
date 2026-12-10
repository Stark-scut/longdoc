"""Regression checks for shared-server RAG reporting and independent input modalities."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from agent.logging import read
from evaluations.direct_qa import run_colembed_rag as rag
from test_agent import Base


class ColEmbedRAG(Base):
    def test_paired_sweep_keeps_renderers_separate_and_reuses_short_documents(self):
        paths = rag.e2e.page_paths(self.data / "images_1024", "doc.pdf")
        evidence = rag.EvidenceInput([paths], self.config["blocks"], self.config["crop_root"])
        case = {**self.cases[0], "benchmark_sample_index": 42, "doc_type": "Report", "evidence_sources": "['Figure']"}
        plans = {k: [({**case, "input_page_indices": list(range(min(k, 2))), "requested_top_k": k,
                      "effective_top_k": min(k, 2), "retrieved_all_gold": True}, paths[:k])]
                 for k in (1, 2, 3)}
        output = self.root / "rag"
        output.mkdir()
        args = SimpleNamespace(output_dir=output, port=8056, gpu_id=0, concurrency=2, gpu_memory_utilization=0.50,
                               model_path=Path(self.config["model_path"]), max_model_len=131072, ready_timeout=1, timeout=1)
        generations = []

        def chat(session, url, model, key, messages, tokens, timeout, thinking, **kwargs):
            self.assertFalse(thinking)
            self.assertEqual(kwargs["seed"], 0)
            self.assertFalse(session.trust_env)
            if tokens == rag.GENERATION_TOKENS:
                parts = messages[0]["content"]
                generations.append(tuple(part["text"] for part in parts if part["type"] == "text"))
                return "The item is red.", {"finish_reason": "stop"}
            self.assertIn("Analysis:The item is red.", messages[1]["content"])
            return "Extracted answer: red\nAnswer format: Str", {"finish_reason": "stop"}

        process = SimpleNamespace(poll=lambda: None)
        with (patch.object(rag, "port_available", return_value=True), patch.object(rag, "wait_ready"),
              patch.object(rag, "stop_groups"), patch.object(rag.subprocess, "Popen", return_value=process) as launch,
              patch.object(rag.e2e, "chat", side_effect=chat)):
            self.assertEqual(rag.run(args, plans, evidence, 3, "extract"), 0)
            self.assertEqual(rag.run(args, plans, evidence, 3, "extract"), 0)
        self.assertEqual(launch.call_count, 1)
        self.assertEqual(len(generations), 4)
        self.assertEqual(sum(any("OCR_SENTINEL" in text for text in parts) for parts in generations), 2)
        self.assertEqual(sum(any(text == "Page 1:" for text in parts) for parts in generations), 2)
        for arm in rag.REFERENCES:
            report = output / arm / "top_03" / "merged.json"
            self.assertEqual(read(report)[0]["effective_top_k"], 2)
            self.assertEqual(read(report)[0]["score"], 1.0)
            self.assertTrue(report.with_suffix(".txt").is_file())
        self.assertEqual(read(output / "summary.json")[-1]["short_document_questions"], 1)

    def test_failed_extraction_resumes_from_checkpointed_answer(self):
        case = self.cases[0]
        paths = rag.e2e.page_paths(self.data / "images_1024", "doc.pdf")[:1]
        output = self.root / "checkpoint.json"
        endpoint = "http://127.0.0.1:8056/v1"
        with patch.object(rag.e2e, "chat", side_effect=[("red", {}), ("bad extraction", {})]) as chat:
            rag.evaluate(output, case, paths, None, "extract", endpoint, 1, Event())
            self.assertEqual(chat.call_count, 2)
        self.assertEqual(read(output)["error_phase"], "extraction_scoring")
        with patch.object(rag.e2e, "chat", return_value=("Extracted answer: red\nAnswer format: Str", {})) as chat:
            rag.evaluate(output, case, paths, None, "extract", endpoint, 1, Event())
            self.assertEqual(chat.call_count, 1)
        self.assertEqual(read(output)["status"], "complete")
        self.assertEqual(read(output)["score"], 1.0)
