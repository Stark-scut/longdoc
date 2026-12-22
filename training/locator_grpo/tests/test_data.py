import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.locator_grpo import data
from training.reasoner_rl.docscope import lines


class DataTest(unittest.TestCase):
    def test_public_rows_and_pages(self):
        selection, plan = data.select()
        self.assertEqual(len({row["qid"] for row in selection}), 40)
        self.assertEqual(set(plan["documents"]), {row["doc_id"] for row in selection})
        self.assertLess(len(plan["documents"]), 13)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data.write_rows(root, selection)
            records = list(lines(root / "fixed.jsonl"))
            for i, (row, item) in enumerate(zip(selection, records, strict=True)):
                self.assertEqual(item["messages"], [{"role": "user", "content": row["question"]}])
                self.assertEqual(
                    json.loads(item["solution"]),
                    {"qid": row["qid"], "doc_id": row["doc_id"], "bench_row": i},
                )
                self.assertEqual(set(item), {"messages", "solution"})
            self.assertEqual(len(data.documents(plan)), len(plan["documents"]))
