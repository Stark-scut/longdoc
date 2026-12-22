"""Create a separate cn5 GRPO environment. Run with ../.venv_grpo/bin/python -IB."""

import argparse
import importlib.metadata as md
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

WORK = Path(__file__).resolve().parents[3]
SRC = WORK / ".venv_grpo"
DST = WORK / ".venv_grpo_ds0199"
SITE = Path("lib/python3.12/site-packages")
VERSION = "0.19.9"
MARK = DST / ".grpo-source-versions.json"
EXTRAS = {"hjson": "3.1.0", "msgpack": "1.1.2", "wheel": "0.45.1"}


def packages(root):
    return {
        d.name.lower().replace("_", "-"): d.version
        for d in md.distributions(path=[str(root / SITE)])
    }


def check_source():
    if (
        Path(sys.prefix) != SRC
        or sys.version_info[:2] != (3, 12)
        or not sys.flags.isolated
    ):
        raise SystemExit(f"Run with {SRC}/bin/python -IB")
    versions = packages(SRC)
    for name, version in {
        "torch": "2.11.0+cu129",
        "ms-swift": "4.5.0",
        "vllm": "0.24.0+cu129",
    }.items():
        if versions.get(name) != version:
            raise RuntimeError(f"Unexpected {name} version: {versions.get(name)}")
    if "deepspeed" in versions:
        raise RuntimeError("Source environment already contains DeepSpeed")
    for entry in (SRC / "bin").iterdir():
        if (
            not entry.is_symlink()
            and entry.is_file()
            and entry.stat().st_size < 1024 * 1024
        ):
            data = entry.read_bytes()
            if entry.name.startswith("activate") or b"\x00" in data:
                continue
            if os.fsencode(SRC) in data and not data.startswith(
                b"#!" + os.fsencode(SRC / "bin/python")
            ):
                raise RuntimeError(f"Unexpected executable path in {entry}")
    print("Source", SRC, "packages", len(versions), "target", DST, flush=True)
    return versions


def clone(versions):
    # A new venv supplies its own activation scripts, sys.prefix and interpreter links.
    # Do not hard-link site-packages or copy the old absolute script shebangs.
    DST.mkdir(exist_ok=False)
    venv.EnvBuilder(with_pip=False, symlinks=True).create(DST)
    for name in (SITE, Path("share")):
        shutil.copytree(
            SRC / name,
            DST / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for old in (SRC / "bin").iterdir():
        if old.is_symlink() or not old.is_file() or old.name.startswith("activate"):
            continue
        new = DST / "bin" / old.name
        if new.exists() or new.is_symlink():
            continue
        with old.open("rb") as f:
            first = f.readline(4096)
            if first.startswith(b"#!" + os.fsencode(SRC / "bin/python")):
                with new.open("xb") as out:
                    out.write(first.replace(os.fsencode(SRC), os.fsencode(DST), 1))
                    shutil.copyfileobj(f, out)
                shutil.copymode(old, new)
            else:
                shutil.copy2(old, new)
    if packages(DST) != versions:
        raise RuntimeError("Package copy mismatch")
    MARK.write_text(json.dumps(versions, sort_keys=True, indent=2))


def check_copy(versions):
    copied = packages(DST)
    if (
        DST.is_symlink()
        or not MARK.is_file()
        or json.loads(MARK.read_text()) != versions
    ):
        raise RuntimeError(
            f"Unrecognized or incomplete environment at {DST}. Will not overwrite."
        )
    for name, version in versions.items():
        if copied.get(name) != version:
            raise RuntimeError(f"Original dependency changed in copy: {name}")
    for name in ["torch/__init__.py", "swift/__init__.py", "pip/__init__.py"]:
        if (DST / SITE / name).samefile(SRC / SITE / name):
            raise RuntimeError(f"Unexpected shared file: {name}")
    for name in ("swift", "torchrun", "vllm"):
        with (DST / "bin" / name).open("rb") as f:
            if f.readline().strip() != b"#!" + os.fsencode(DST / "bin/python"):
                raise RuntimeError(f"Bad interpreter in {name}")


VERIFY = """
import sys, pathlib, importlib.metadata as md
root=pathlib.Path(sys.argv[1])
if pathlib.Path(sys.prefix)!=root or pathlib.Path(sys.argv[2]) in pathlib.Path(sys.prefix).parents:
    raise RuntimeError('Wrong target interpreter')
if any(str(pathlib.Path(sys.argv[2])/'lib') in p for p in sys.path):
    raise RuntimeError('Old site-packages leaked into the new interpreter')
if len(sys.argv)==3:
    sys.exit(0)
import torch, deepspeed, swift, accelerate, transformers, vllm
from accelerate.utils import is_deepspeed_available
from transformers.integrations.deepspeed import HfDeepSpeedConfig
from deepspeed.runtime.zero.config import DeepSpeedZeroConfig
for mod in (torch,deepspeed,swift,accelerate,transformers,vllm):
    if not pathlib.Path(mod.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f'Unexpected import path: {mod.__file__}')
if not is_deepspeed_available() or md.version('deepspeed')!=sys.argv[3]:
    raise RuntimeError('DeepSpeed unavailable or incorrect version')
file=pathlib.Path(swift.__file__).parent/'config/zero2.json'
config=HfDeepSpeedConfig(str(file))
zero=DeepSpeedZeroConfig(**config.config['zero_optimization'])
if int(zero.stage)!=2:
    raise RuntimeError('Expected ZeRO-2')
print('Python',sys.executable)
print('PASS: DeepSpeed',deepspeed.__version__,'torch',torch.__version__,'ZeRO stage',zero.stage)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "install", "verify"])
    args = parser.parse_args()
    versions = check_source()
    cuda = Path(os.environ.get("GRPO_CUDA_HOME", "/usr/local/cuda-12.4"))
    nvcc = subprocess.check_output([cuda / "bin/nvcc", "--version"], text=True)
    if "release 12." not in nvcc:
        raise RuntimeError("Use CUDA 12.x for this environment")
    print(nvcc.splitlines()[-2], flush=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("DS_BUILD_", "PIP_", "PYTHON", "CONDA_"))
    }
    env.pop("DS_ACCELERATOR", None)
    env.pop("DS_SKIP_CUDA_CHECK", None)
    env.update(
        CUDA_HOME=str(cuda),
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TORCH_EXTENSIONS_DIR=str(DST / ".torch_extensions"),
        OMP_NUM_THREADS="2",
        PATH=f"{DST}/bin:{cuda}/bin:{os.environ['PATH']}",
        VIRTUAL_ENV=str(DST),
    )
    pip = ["-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
    if args.action == "check":
        subprocess.run([sys.executable, "-IB", *pip, "check"], env=env, check=True)
        print("Missing additional packages:", [k for k in EXTRAS if k not in versions])
        print("Target exists:", DST.exists())
        return
    if args.action == "install" and not DST.exists():
        print("Copying the local packages into a new venv...", flush=True)
        clone(versions)
    check_copy(versions)
    py = [str(DST / "bin/python"), "-IB"]
    subprocess.run([*py, "-c", VERIFY, str(DST), str(SRC)], env=env, check=True)
    if args.action == "install":
        install = [
            *py,
            *pip,
            "install",
            "--no-deps",
            "--index-url",
            os.environ.get("GRPO_INDEX_URL", "https://pypi.org/simple"),
        ]
        extras = [f"{k}=={v}" for k, v in EXTRAS.items() if k not in versions]
        if extras:
            subprocess.run(
                [*install, "--only-binary=:all:", *extras], env=env, check=True
            )
        subprocess.run(
            [*install, "--no-build-isolation", f"deepspeed=={VERSION}"],
            env={**env, "DS_BUILD_OPS": "0", "DS_ACCELERATOR": "cuda"},
            check=True,
        )
    check_copy(versions)
    subprocess.run([*py, *pip, "check"], env=env, check=True)
    subprocess.run(
        [*py, "-c", VERIFY, str(DST), str(SRC), VERSION], env=env, check=True
    )


if __name__ == "__main__":
    main()
