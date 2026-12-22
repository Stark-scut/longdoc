"""DocScope GRPO pilot. Run from the repository root using .venv_grpo."""
import argparse
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys

from agent.logging import atomic, read, sha
from agent.launcher import check_gpus
from agent.reasoner import V5C_PROMPT
from .gpu_monitor import wait_with_monitor
from .prepare import BASE, OUT, MAX_IMAGES, R

HERE = Path(__file__).resolve().parent
GIB = 1024**3
PILOT_211 = OUT / 'comparisons/pair_20261215_114224_2432637'


def arguments(mode, steps, output, lr=None, *, fixed_data=None, seed=42, quantity_bm25=False):
    full = mode in ('full', 'full_llm', 'p3')
    if quantity_bm25 and fixed_data is None:
        raise ValueError('Quantity v2 requires the fixed BM25 dataset')
    flags = [
        '--rlhf_type', 'grpo', '--model', str(BASE), '--model_type', 'qwen3_5',
        '--tuner_type', 'full' if full else mode, '--torch_dtype', 'bfloat16', '--attn_impl', 'flash_attn',
        '--enable_thinking', 'false', '--dataset', str(fixed_data or OUT / 'train.jsonl'),
        '--split_dataset_ratio', '0', '--external_plugins', str(HERE / 'plugin.py'),
        '--reward_funcs', 'docscope_quantity_v2' if quantity_bm25 else 'docscope_numeric',
        '--beta', '0', '--num_generations', '4',
        '--per_device_train_batch_size', '1', '--gradient_accumulation_steps', '1' if full else '4',
        '--dynamic_sample', 'false' if fixed_data else 'true', '--max_resample_times', '3',
        '--temperature', '0.8', '--top_p', '1.0', '--top_k', '0',
        '--max_length', '9216' if quantity_bm25 else '7168',
        '--max_completion_length', '1024', '--truncation_strategy', 'delete',
        '--use_vllm', 'true', '--vllm_mode', 'colocate', '--vllm_tensor_parallel_size', '1',
        '--vllm_gpu_memory_utilization', '0.53', '--vllm_max_model_len', '10240' if quantity_bm25 else '8192',
        '--vllm_max_num_seqs', '1' if full else '4', '--vllm_enforce_eager', 'true',
        '--vllm_enable_prefix_caching', 'false', '--vllm_mm_processor_cache_gb', '0',
        '--vllm_limit_mm_per_prompt', json.dumps({'image': MAX_IMAGES, 'video': 0}),
        '--vllm_engine_kwargs', json.dumps({'mm_processor_kwargs':{'min_pixels':4096, 'max_pixels':1048576}}),
        '--sleep_level', '2', '--learning_rate', str(lr or (1e-6 if full else 1e-5)),
        '--lr_scheduler_type', 'constant', '--warmup_ratio', '0', '--max_steps', str(steps),
        '--logging_steps', '1', '--log_completions', 'true', '--eval_strategy', 'no',
        '--save_strategy', 'steps', '--save_steps', str(steps), '--save_only_model', 'true',
        '--report_to', 'none', '--dataloader_num_workers', '0', '--output_dir', str(output),
        '--add_version', 'false', '--seed', str(seed), '--data_seed', '42',
    ]
    if fixed_data:
        flags += ['--dataset_shuffle', 'false', '--train_dataloader_shuffle', 'false']
    if full:
        freeze_vit = 'true' if mode in ('full_llm', 'p3') else 'false'
        freeze_aligner = 'true' if mode == 'full_llm' else 'false'
        flags += ['--freeze_llm','false','--freeze_vit',freeze_vit,'--freeze_aligner',freeze_aligner,
                  '--fsdp', str(HERE / 'full_fsdp2.json'), '--gradient_checkpointing','false',
                  '--vit_gradient_checkpointing','false','--move_model_batches','8']
    else:
        flags += ['--target_modules','all-linear','--lora_rank','16','--lora_alpha','32',
                  '--lora_dropout','0','--freeze_vit','true','--freeze_aligner','true',
                  '--vllm_enable_lora','false','--gradient_checkpointing','true',
                  '--offload_model','true','--offload_optimizer','true']
    if mode in ('full_llm', 'p3'):
        # Reuse only the scope guard and timers from the hybrid plugin.
        flags.insert(flags.index('--reward_funcs'), str(HERE / 'docscope_hybrid_plugin.py'))
        flags += ['--callbacks', 'docscope_p3' if mode == 'p3' else 'docscope_full_llm']
    return flags


def verify(folder, mode, steps):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    ckpt = folder / f'checkpoint-{steps}'
    state = read(ckpt / 'trainer_state.json')
    grads = [float(s['grad_norm']) for s in state['log_history'] if 'grad_norm' in s]
    print('grad_norm', grads, flush=True)
    if (state['global_step'] != steps or not grads or not all(map(math.isfinite, grads))
            or not any(g > 0 for g in grads)):
        raise RuntimeError('No finite nonzero gradient observed. Inspect rewards and generated JSON.')
    if mode == 'lora':
        tensors = load_file(str(ckpt / 'adapter_model.safetensors'))
        if not all(t.isfinite().all() for t in tensors.values()) or not any(
                'lora_B' in k and t.count_nonzero() > 0 for k,t in tensors.items()):
            raise RuntimeError('Invalid LoRA tensors or no change in the initially zero B matrices')
    else:
        old = read(BASE / 'model.safetensors.index.json')['weight_map']
        new_idx = ckpt / 'model.safetensors.index.json'
        new = read(new_idx)['weight_map'] if new_idx.exists() else dict.fromkeys(old, 'model.safetensors')
        prefixes = ('model.language_model.layers.', 'model.visual.blocks.', 'model.visual.merger.')
        if mode in ('full_llm', 'p3'):
            # Frozen parameters can change storage dtype during full-state export.
            # P3 updates the merger, P2 freezes it along with the ViT.
            visual = {k for k in old if k.startswith('model.visual.')}
            if not visual or not any(k.startswith('model.visual.merger.') for k in visual):
                raise ValueError('Missing visual or merger weights in base model')
            if mode == 'p3':
                visual = {k for k in visual if not k.startswith('model.visual.merger.')}
                if not visual:
                    raise ValueError('No frozen ViT weights found')
            for k in sorted(visual):
                with safe_open(BASE / old[k], framework='pt') as a, safe_open(ckpt / new[k], framework='pt') as b:
                    if not torch.equal(a.get_tensor(k).float(), b.get_tensor(k).float()):
                        raise ValueError(f'Frozen parameter changed: {k}')
            print('Frozen visual tensors verified:', len(visual), flush=True)
            prefixes = (prefixes[0], prefixes[2]) if mode == 'p3' else prefixes[:1]
        for prefix in prefixes:
            changed = False
            for k in sorted(old):
                if not k.startswith(prefix) or not k.endswith('.weight'):
                    continue
                with safe_open(BASE / old[k], framework='pt') as a, safe_open(ckpt / new[k], framework='pt') as b:
                    x, y = a.get_tensor(k), b.get_tensor(k)
                    if not y.isfinite().all():
                        raise ValueError(f'Invalid values in {k}')
                    if not torch.equal(x.float(), y.float()):
                        print('Weight change confirmed:', k)
                        changed = True
                        break
            if not changed:
                raise RuntimeError(f'Could not confirm updates in {prefix}')
    print('Update verified:', ckpt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['lora','full','full_llm','p3'],
                   help='P2 full_llm freezes ViT and merger. P3 freezes ViT only.')
    p.add_argument('--wait', action='store_true', help='P3: wait for all four GPUs before launching once')
    p.add_argument('--gpus', required=True, help='One physical GPU for LoRA or four for full')
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--lr', type=float)
    p.add_argument('--comparison-dir', type=Path, help='Prepared by the paired benchmark')
    p.add_argument('--quantity-bm25', action='store_true',
                   help='Use DocScope Dev+Test, T1+BM25, 8192 input tokens and quantity reward v2')
    p.add_argument('--repeat-seed', type=int, help='Repeat Full-211 from the base with a new Swift seed and fixed data order')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    full = args.mode in ('full', 'full_llm', 'p3')
    if args.wait and args.mode != 'p3':
        p.error('--wait requires p3')
    repeat = args.repeat_seed is not None
    if repeat and (args.mode != 'full' or args.repeat_seed == 42 or not 0 <= args.repeat_seed <= 2**32 - 4):
        p.error('--repeat-seed requires full and a valid new seed distinct from 42')
    if args.quantity_bm25 and (repeat or args.comparison_dir):
        p.error('--quantity-bm25 cannot be used with the original pilot comparison or repeat')
    if not args.quantity_bm25 and (args.mode in ('full_llm', 'p3') or repeat):
        if args.comparison_dir or args.lr is not None or args.steps != 211:
            p.error('Use --steps 211 and the original data and learning rate')
        args.comparison_dir = PILOT_211
    ids = [int(x) for x in args.gpus.split(',')]
    if len(set(ids)) != len(ids) or len(ids) != (4 if full else 1) or min(ids)<0:
        p.error('Specify distinct GPU IDs, one for lora and four for full')
    if args.steps < 1 or (args.lr is not None and not (0 < args.lr < 1)):
        p.error('Invalid steps or learning rate')
    label = f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    folder = OUT/'runs'/label
    fixed_data = None
    if args.quantity_bm25:
        from .docscope_pages import ROOT
        root = ROOT/'bm25'
        fixed_data = root/'train.jsonl'
        dataset = read(root/'manifest.json')
        if (dataset['reward'] != 'docscope_quantity_v2' or dataset['retriever'] != 'bm25'
                or dataset['max_tokens'] > 8192 or dataset['max_images'] > MAX_IMAGES
                or sha(fixed_data) != dataset['sha'] or sha(root/'train.audit.jsonl') != dataset['audit_sha']):
            raise ValueError('Changed BM25 dataset or incompatible limits')
        dataset['reward_sha'] = sha(HERE/'quantity_reward.py')
        folder = (Path('/media/data4/leizh/docscope_grpo_598') if full else ROOT)/'runs'/label
    else:
        dataset = read(OUT/'manifest.json')
        if sha(OUT/'train.jsonl') != dataset['train']['sha']:
            raise ValueError('Changed training data')
    if sha(V5C_PROMPT) != dataset['prompt_sha']:
        raise ValueError('Changed Reasoner prompt')
    if args.comparison_dir:
        root = args.comparison_dir.resolve()
        fixed_data = root/'fixed.jsonl'
        plan = read(root/'plan.json')
        if (plan['steps'] != args.steps or plan['source'] != dataset['train']['sha']
                or sha(fixed_data) != plan['fixed_sha']):
            p.error('Comparison dataset does not match the plan')
        folder = root/args.mode
        dataset = dict(dataset, comparison=plan)
        if args.mode in ('full_llm', 'p3') or repeat:
            if repeat:
                label = f'full_211_repeat_seed{args.repeat_seed}'
                dataset['repeat'] = dict(source=str(root/'full'), seed=args.repeat_seed, data_seed=42)
            else:
                label = 'p3_llm_aligner' if args.mode == 'p3' else 'p2_full_llm'
            folder = Path('/media/data4/leizh/docscope_grpo_pilot') / f"{label}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
            prior = read(root/'full/pilot.json')['command']
            expected = arguments('full', 211, root/'full', fixed_data=fixed_data)
            if prior[prior.index('--rlhf_type'):] != expected:
                p.error('Original Full-211 training flags changed')
            previous = read(root/'full/args.json')
            if any(previous[k] != v for k, v in read(HERE/'full_fsdp2.json').items()):
                p.error('FSDP2 settings differ from Full-211')
    cmd = [sys.executable, '-B', '-u', '-m']
    if full:
        cmd += ['torch.distributed.run','--standalone','--nproc-per-node=4','--module']
    cmd += ['swift.cli.rlhf', *arguments(args.mode, args.steps, folder, args.lr, fixed_data=fixed_data,
                                        seed=args.repeat_seed if repeat else 42, quantity_bm25=args.quantity_bm25)]
    print('Run directory:', folder, '\nPhysical GPUs:', ids, '\n', shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    os.environ.update(AGENT_REQUIRE_IDLE='1', AGENT_GPU_WAIT_SECONDS='0')
    if args.wait:
        from .p3_monitor import wait_and_lock
        locks = wait_and_lock(ids, OUT, folder.parent)
    else:
        locks = []
        for gpu in sorted(ids):
            handle = (OUT/f'gpu{gpu}.lock').open('a')
            fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(handle)
        check_gpus(ids)
    import psutil
    folder.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(folder.parent).free < (76 if full else 35)*GIB:
        raise RuntimeError('Insufficient disk for model-only checkpoint plus reserve')
    if psutil.virtual_memory().available < (210 if full else 50)*GIB:
        raise RuntimeError('Insufficient host memory for rollout and CPU offload')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str,ids)), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONPATH=str(R)+os.pathsep+os.getenv('PYTHONPATH',''), OMP_NUM_THREADS='4',
               IMAGE_MIN_TOKEN_NUM='4', IMAGE_MAX_TOKEN_NUM='1024', HF_HUB_OFFLINE='1',
               MODELSCOPE_CACHE=str(OUT/'cache'), HF_DATASETS_CACHE=str(OUT/'cache/hf'),
               TOKENIZERS_PARALLELISM='false', VLLM_WORKER_MULTIPROC_METHOD='spawn',
               VLLM_USE_FLASHINFER_SAMPLER='0', VLLM_USE_V2_MODEL_RUNNER='0',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', NCCL_IB_DISABLE='1', NCCL_NET='Socket')
    for key in ('MASTER_ADDR','MASTER_PORT','RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE','NPROC_PER_NODE'):
        env.pop(key, None)
    folder.mkdir(parents=True)
    atomic(folder/'pilot.json',dict(command=cmd,gpus=ids,manifest=dataset))
    child = subprocess.Popen(cmd, cwd=R, env=env, start_new_session=True)
    def stop(sig, frame):
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    # The paired benchmark already samples both jobs from their parent.
    if os.environ.get('DOCSCOPE_MONITORED_FOLDER') == str(folder):
        code = child.wait()
    else:
        code = wait_with_monitor(child, folder, ids)
    if code:
        raise SystemExit(f'Training exited with code {code}')
    verify(folder, args.mode, args.steps)


if __name__ == '__main__':
    main()
