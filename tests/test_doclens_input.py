import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluations/direct_qa"))
from doclens_input import DocLensPage, page_parts, messages


class DocLensTest(unittest.TestCase):
    def test_two_pages(self):
        md = "# Sales\n![](images/a.jpg)\n"
        pages = [DocLensPage(3, Path("3.jpeg"), md, (Path("a.jpg"), Path("b.jpg"))),
                 DocLensPage(8, Path("8.jpeg"), "Page 8 text", ())]
        parts = page_parts(pages, lambda path: {"type": "image_url", "image_url": {"url": str(path)}})
        system, user = messages(parts, "What were sales?", "Read")
        self.assertEqual(system, {"role": "system", "content": "Read"})
        content = user["content"]
        self.assertEqual(len(content), 13)
        self.assertEqual([(i, p["image_url"]["url"]) for i, p in enumerate(content)
                          if p["type"] == "image_url"], [(1, "3.jpeg"), (5, "a.jpg"),
                                                         (6, "b.jpg"), (8, "8.jpeg")])
        self.assertEqual(content[3]["text"], md)
        self.assertEqual(content[10]["text"], "Page 8 text")
        self.assertEqual(content[4], content[11])
        self.assertEqual(content[-1]["text"], "\n\n**Question**: What were sales?\n\n**Your Output**:")
        self.assertEqual(len(parts), 12)
