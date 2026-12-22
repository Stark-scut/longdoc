"""Fetch only the pinned public Microsoft release. No remote code execution."""
import fcntl
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

R = Path(__file__).resolve().parents[2]
X = R.parent / "aaai_commit/data/XL-DocBench"
REV = "72954bd70ffffe230f08b57c57fa9274ec14d7ea"
O = R / "output/cn5_p0_20261215"
def fetch():
    api = json.loads((O / "xl_api.json").read_bytes())
    assert api['sha'] == REV and api['id'] == 'microsoft/XL-DocBench'
    for folder in ['original', 'documents', 'reports', 'processed', 'paddleocr18']:
        (X / folder).mkdir(exist_ok=True, parents=True)
    hashes = {}
    with (X / 'reports/release.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for item in api['siblings']:
            rel = item['rfilename']
            if Path(rel).name.startswith('.') or rel.startswith('results/'):
                continue
            path = X / 'original' / rel
            assert path.resolve().is_relative_to(X / 'original')
            path.parent.mkdir(exist_ok=True, parents=True)
            if not path.exists():
                assert shutil.disk_usage(X).free > 32*2**30
                part = path.with_name(path.name+'.part')
                url = f'https://huggingface.co/datasets/microsoft/XL-DocBench/resolve/{REV}/{rel}'
                subprocess.run(['curl','--proto','=https','-fsSL','--retry','3','--connect-timeout','12',
                                '--max-time','90','--max-filesize','8388608','-o',str(part),url], check=True)
                if rel.endswith('.jsonl'):
                    for line in part.open():
                        json.loads(line)
                elif rel.endswith('.json'):
                    json.loads(part.read_text())
                part.rename(path)
                time.sleep(.4)
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(rel,path.stat().st_size,hashes[rel],flush=True)
        (X/'reports/revision.json').write_text(json.dumps(dict(revision=REV,sha256=hashes),indent=2))
if __name__ == '__main__':
    fetch()
