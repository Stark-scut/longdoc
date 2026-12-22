"""Matched DocScope LoRA/full GRPO run. Invoke from the repository root."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time

import psutil

from agent.launcher import check_gpus
from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import jsonl, lines
from .gpu_monitor import gpu_sample
from .prepare import BASE, OUT, R
from .train import GIB


def select_prompts(pairs, steps):
    # In a full pass retain both evidence variants and the original row order.
    if steps == len(pairs):
        return pairs
    selected, used = [], set()
    for step in range(steps):
        state = ('T1', 'T2')[step % 2]
        for row, meta in pairs:
            if meta['state'] == state and meta['doc_id'] not in used:
                selected.append((row, meta))
                used.add(meta['doc_id'])
                break
        else:
            raise ValueError(f'Not enough distinct documents for {steps} balanced prompts. '
                             f'Use --steps {len(pairs)} for a full pass.')
    return selected


def prepare(root, steps, devices):
    data = OUT/'train.jsonl'
    manifest = read(OUT/'manifest.json')
    if sha(data) != manifest['train']['sha']:
        raise ValueError('Training data changed')
    # The pilot manifest already uses a fixed, shuffled order.
    pairs = list(zip(lines(data), lines(OUT/'train.audit.jsonl'), strict=True))
    held_out = {x['doc_id'] for x in lines(OUT/'validation.audit.jsonl')}
    selected = select_prompts(pairs, steps)
    used = {m['doc_id'] for _, m in selected}
    if used & held_out:
        raise ValueError('Training and validation documents overlap')
    jsonl(root/'fixed.jsonl', (r for r, _ in selected))
    jsonl(root/'fixed.audit.jsonl', (m for _, m in selected))
    plan = dict(steps=steps, devices=devices, source=sha(data), fixed_sha=sha(root/'fixed.jsonl'),
                validation_sha=manifest['validation']['sha'], docs=len(used), full_pass=steps == len(pairs),
                questions=len({m['qid'] for _, m in selected}),
                states=Counter(m['state'] for _, m in selected), generations=4)
    atomic(root/'plan.json', plan)
    print(root, plan, flush=True)
    return plan


def pss_gib(pid):
    total = 0
    try:
        parent = psutil.Process(pid)
        for proc in [parent, *parent.children(recursive=True)]:
            try:
                total += proc.memory_full_info().pss
            except (psutil.Error, OSError, AttributeError):
                continue
    except psutil.Error:
        return None
    return round(total / GIB, 3) if total else None


def summarize(root, mode, plan, seconds, samples, code):
    ids = plan['devices'][mode]
    result = dict(exit_code=code, wall_s=round(seconds, 2), gpu_hours=round(seconds*len(ids)/3600, 4))
    if samples:
        result['sampled_peak_mib'] = {i: max(s['gpu'][i][0] for s in samples) for i in ids}
        result['avg_gpu_util_pct'] = round(statistics.mean(s['gpu'][i][1] for s in samples for i in ids), 2)
        result['peak_host_pss_gib'] = max((s['pss'] for s in samples if s['pss'] is not None), default=None)
    ckpt = root/mode/f"checkpoint-{plan['steps']}"
    if (ckpt/'trainer_state.json').exists():
        records = read(ckpt/'trainer_state.json')['log_history']
        # Swift saves the checkpoint before logging the final train_runtime.
        log = root/mode/'logging.jsonl'
        if log.exists():
            records.extend(s for s in lines(log) if 'train_runtime' in s and 'grad_norm' not in s)
        steps = [s for s in records if 'grad_norm' in s]
        result.update(checkpoint_bytes=sum(f.stat().st_size for f in ckpt.rglob('*') if f.is_file()),
                      train_s=next((s['train_runtime'] for s in records if 'train_runtime' in s), None),
                      steps=len(steps), nonzero_grad_steps=sum(s['grad_norm'] > 0 for s in steps),
                      mixed_reward_steps=sum(s['reward_std'] > 0 for s in steps))
        if steps:
            result['median_step_s'] = round(statistics.median(s['step_time'] for s in (steps[1:] or steps)), 2)
            result['generated_tokens_est'] = round(sum(s['completions/mean_length']*4 for s in steps))
            if result['train_s']:
                result['train_gpu_hours'] = round(result['train_s']*len(ids)/3600, 4)
                result['prompts_per_gpu_hour'] = round(len(steps)*3600/result['train_s']/len(ids), 2)
    atomic(root/f'{mode}_resources.json', result)
    print(mode, result, flush=True)
    return result


def train_command(root, mode, plan):
    ids = ','.join(map(str, plan['devices'][mode]))
    return [sys.executable, '-B', '-u', '-m', 'training.docscope_grpo.train', mode, '--gpus', ids,
            '--steps', str(plan['steps']), '--comparison-dir', str(root)]


def train_pair(root, plan):
    active, reports, samples, starts = {}, {}, {}, {}
    try:
        for mode in plan['devices']:
            with (root/f'{mode}.log').open('x') as log:
                starts[mode] = time.monotonic()
                active[mode] = subprocess.Popen(train_command(root, mode, plan), cwd=R,
                                                env=dict(os.environ, DOCSCOPE_MONITORED_FOLDER=str((root/mode).resolve())),
                                                stdout=log, stderr=subprocess.STDOUT)
            print(mode, 'pid', active[mode].pid, flush=True)
            samples[mode] = []
        with (root/'resources.jsonl').open('x') as log:
            while active:
                for mode, proc in list(active.items()):
                    if proc.poll() is not None:
                        reports[mode] = summarize(root, mode, plan, time.monotonic()-starts[mode],
                                                  samples[mode], proc.returncode)
                        del active[mode]
                if not active:
                    break
                try:
                    gpu = gpu_sample()
                    for mode, proc in active.items():
                        sample = dict(mode=mode, elapsed=round(time.monotonic()-starts[mode], 2),
                                      gpu={i:gpu[i] for i in plan['devices'][mode]}, pss=pss_gib(proc.pid))
                        samples[mode].append(sample)
                        print(json.dumps(sample), file=log, flush=True)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    print('GPU sampling failed', exc, flush=True)
                time.sleep(5)
    finally:
        for proc in active.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in active.values():
            proc.wait()
    return reports


def prompts(folder):
    # Swift can flush the final step twice.
    by_step = {}
    file = folder/'completions.jsonl'
    if not file.exists():
        return None
    for row in lines(file):
        step = int(row['step'][0])
        hashes = {hashlib.sha256(p.encode()).hexdigest() for p in row['prompt']}
        if len(row['prompt']) != 4 or len(hashes) != 1:
            return None
        by_step[step] = hashes.pop()
    return [by_step[k] for k in sorted(by_step)]


def evaluate(root, plan, results):
    summaries = {}
    for file in sorted((OUT/'eval').glob('*/summary.json'), reverse=True):
        info = read(file)
        if info.get('checkpoint') == str(BASE) and info.get('data_sha') == plan['validation_sha']:
            summaries['base'] = info
            break
    for mode, ids in plan['devices'].items():
        if results[mode]['exit_code']:
            continue
        command = [sys.executable, '-B', '-u', '-m', 'training.docscope_grpo.evaluate',
                   '--gpu', str(ids[0]), '--checkpoint', str(root/mode/f"checkpoint-{plan['steps']}"),
                   '--output-dir', str(root/f'eval_{mode}')]
        print('Evaluating', mode, flush=True)
        with (root/f'eval_{mode}.log').open('x') as f:
            code = subprocess.call(command, cwd=R, stdout=f, stderr=subprocess.STDOUT)
        if code:
            print(mode, 'evaluation failed', code, flush=True)
            continue
        info = read(root/f'eval_{mode}/summary.json')
        if info['data_sha'] != plan['validation_sha']:
            raise ValueError('Validation data changed during benchmark')
        summaries[mode] = info
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lora-gpu', type=int, default=0)
    parser.add_argument('--full-gpus', default='2,3,4,5')
    parser.add_argument('--steps', type=int, default=32,
                        help='Use the train row count for one full pass, otherwise select distinct documents')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    devices = dict(lora=[args.lora_gpu], full=list(map(int, args.full_gpus.split(','))))
    ids = devices['lora'] + devices['full']
    if min(ids)<0 or len(ids)!=5 or len(set(ids))!=5 or args.steps<1:
        parser.error('Choose five distinct physical GPUs and a positive step count')
    root = OUT/'comparisons'/f"{'dry' if args.dry_run else 'pair'}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    root.mkdir(parents=True)
    plan = prepare(root, args.steps, devices)
    if args.dry_run:
        for mode in devices:
            subprocess.run(train_command(root, mode, plan)+['--dry-run'], cwd=R, check=True)
        return
    os.environ.update(AGENT_REQUIRE_IDLE='1', AGENT_GPU_WAIT_SECONDS='0', OMP_NUM_THREADS='4')
    check_gpus(ids)
    if psutil.virtual_memory().available < 260*GIB or shutil.disk_usage(root).free < 80*GIB:
        raise SystemExit('Paired preflight needs 260 GiB available RAM and 80 GiB free disk')
    def stop(sig, frame):
        raise SystemExit(128 + sig)
    signal.signal(signal.SIGTERM, stop)
    results = train_pair(root, plan)
    same = None
    if all(r['exit_code'] == 0 for r in results.values()):
        a, b = (prompts(root/mode) for mode in devices)
        same = a is not None and a == b and len(set(a)) == args.steps
        print('Same ordered rollout prompts:', same, flush=True)
    metrics = evaluate(root, plan, results)
    gains = {}
    if 'base' in metrics:
        for mode in devices:
            if mode in metrics:
                gains[mode] = {k: round(100*(metrics[mode][k]['accuracy']-metrics['base'][k]['accuracy']), 3)
                               for k in ['all','T1','T2']}
    final = dict(training=results, matched_prompts=same, validation=metrics, gain_pp=gains)
    atomic(root/'summary.json', final)
    print(root/'summary.json', json.dumps(final, indent=2), flush=True)
    if not same or set(devices)-metrics.keys():
        raise SystemExit('Incomplete comparison. Inspect individual logs and prompt alignment.')


if __name__ == '__main__':
    main()
