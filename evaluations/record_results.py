"""Append or refresh one MMLongBench-Doc run in docs/results.md and export Feishu TSV."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/results.md"
HEADER = "编号 方法 TXT LAY CHA TAB FIG SIN MUL UNA ACC F1 分析".split()
LABELS = ["Pure-text (Plain-text)", "Generalized-text (Layout)", "Chart", "Table",
          "Figure", "Single-page", "Cross-page", "Unanswerable"]
# Frozen questions and answers of the v5c and C8192 baselines, independent of run order.
COHORT = {
    838: "b564c520052651857e35ed6417c4679998594c604b2d11e5cac301b34b6f8886",
    859: "dd6b9460bd0ff74a2a66fe4101cdf8f0a5929da4e17fa49e2099bd6f3e1e1e6d",
}
ROW = re.compile(r"^\| \[(\d+)\]\((\.\./output/[^)]+/merged\.txt)\) \| (.*) \|$", re.M)


def metrics(path, agent):
    text = path.read_text()
    rows = json.loads(path.with_suffix(".json").read_text())
    total = 859 if agent else 838
    keys = sorted((r.get("benchmark_sample_index", r["_sample_index"]), r["doc_id"], r["question"],
                   r["answer"], r["answer_format"]) for r in rows)
    if hashlib.sha256(json.dumps(keys).encode()).hexdigest() != COHORT[total]:
        raise ValueError(f"题集与 {total} 题基线不同，请单独分组。{path}")
    states = Counter(r["scoring_status" if agent else "status"] for r in rows)
    done = states["scored" if agent else "complete"]
    if done + states["not_answered"] + states["error"] != total:
        raise ValueError(f"仍有未完成样本 {states}")
    numbers = {}
    for key, value, count in re.findall(
            r"^(?:Evidence Sources: )?(.+?)(?: \| Accuracy|): ([\d.eE+-]+) \| Question Number: (\d+)$",
            text, re.M):
        numbers[key] = (float(value), int(count))
    acc = numbers["Overall Acc"][0]
    if not math.isclose(acc, sum(r.get("score") or 0 for r in rows) / total, abs_tol=1e-9):
        raise ValueError(f"逐题分数与汇总不一致 {path}")
    values = []
    for label in LABELS + ["Overall Acc", "Overall F1-score"]:
        score, n = numbers[label]
        if not 0 <= score <= 1 or (label.startswith("Overall") and n != total):
            raise ValueError(f"指标异常 {path} {label}")
        values.append(f"{100 * score:.2f}" if n else "—")
    status = f"已评 {done}/{total}"
    if states["error"]:
        status += f"，异常 {states['error']}"
    return values, status


def record(text, path, group, name, note):
    link = "../" + str(path.relative_to(ROOT))
    if not link.startswith("../output/") or path.name != "merged.txt" or re.search(r"[()\s|]", link):
        raise ValueError("请使用仓库 output 下的实验目录或 merged.txt，路径中不能有空格、括号或竖线")
    if not name.strip() or re.search(r"[|\t\r\n]", name + (note or "")):
        raise ValueError("方法和备注需单行且不含竖线或制表符")
    values, status = metrics(path, group == "agent")
    marker = f"<!-- results:{group} -->"
    end = text.index("\n" + marker)
    matches = list(ROW.finditer(text))
    old = next((m for m in matches if m[2] == link), None)
    num = int(old[1]) if old else max([9] + [int(m[1]) for m in matches]) + 1
    if old and text.index("<!-- results:", old.end()) != end + 1:
        raise ValueError("该实验已在另一组登记")
    if note is None and old:
        note = old[3].split(" | ")[-1].partition(" · ")[2]
    cells = [f"[{num}]({link})", name, *values, status + (" · " + note if note else "")]
    line = "| " + " | ".join(cells) + " |"
    if old:
        return text[:old.start()] + line + text[old.end():]
    return text[:end] + "\n" + line + text[end:]


def export(text, check=False):
    table = []
    seen = set()
    for m in ROW.finditer(text):
        cells = [m[1], *m[3].split(" | ")]
        if len(cells) != len(HEADER) or m[2] in seen or any(row[0] == m[1] for row in table):
            raise ValueError(f"检查编号和列数 {m[1]}")
        seen.add(m[2])
        if check:
            group = text[text.index("<!-- results:", m.end()):].splitlines()[0]
            values, status = metrics(DOC.parent / m[2], group == "<!-- results:agent -->")
            if cells[2:-1] != values or cells[-1].partition(" · ")[0] != status:
                raise ValueError(f"结果已变化，请刷新记录 {m[1]}")
        table.append(cells)
    if not table:
        raise ValueError("未找到结果行")
    out = io.StringIO()
    csv.writer(out, delimiter="\t", lineterminator="\n").writerows([HEADER, *sorted(table, key=lambda r: int(r[0]))])
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path)
    parser.add_argument("--group", choices=["reasoner", "agent", "other"])
    parser.add_argument("--name")
    parser.add_argument("--note")
    parser.add_argument("--check", action="store_true", help="核验全部已登记结果，不写文件")
    args = parser.parse_args()
    if (args.check and args.run) or (not args.check and not (args.run and args.group and args.name)):
        parser.error("使用 --check，或指定实验目录、--group 和 --name")
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = DOC.read_text()
        if not args.check:
            path = args.run.resolve()
            text = record(text, path / "merged.txt" if path.is_dir() else path, args.group, args.name, args.note)
        tsv = export(text, args.check)
        for target, value in [(DOC, text), (DOC.with_suffix(".tsv"), tsv)]:
            if args.check:
                if target.read_text() != value:
                    raise ValueError(f"文件不同步 {target}")
            else:
                tmp = target.with_suffix(target.suffix + ".tmp")
                tmp.write_text(value)
                tmp.replace(target)
        print(f"共 {len(tsv.splitlines()) - 1} 条实验记录，历史手录表另计。")


if __name__ == "__main__":
    main()
