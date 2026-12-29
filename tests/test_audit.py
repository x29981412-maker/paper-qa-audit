import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import audit
import demo
import train


class AuditTest(unittest.TestCase):
    def test_paired_coverage(self):
        a, b = audit.build()["retrieval"]
        self.assertEqual((a["before"],a["after"]), (75,80))
        self.assertEqual((b["before"],b["after"],b["gained"],b["lost"]), (85,85,2,2))

    def test_grouped_selection(self):
        r = audit.build()["ranker"]
        self.assertEqual((r["picked"],r["mixed_picked"],r["mixed_questions"]), (90,22,31))

    def test_counterfactual(self):
        rows = audit.build()["replay"]
        r = next(row for row in rows if row["threshold"] == "0.10")
        self.assertEqual([r[k] for k in ("changes","broken","fixed")], [18,9,0])
        self.assertEqual([x["changes"] for x in rows], sorted([x["changes"] for x in rows], reverse=True))

    def test_strict_margin_and_text_normalization(self):
        rows = audit.table(audit.ROOT/"data", "demo_queue", "id current candidate current_score candidate_score")
        self.assertEqual(audit.review_queue(rows), [("sample-d",Decimal(".42")),("sample-a",Decimal(".16"))])
        with self.assertRaises(ValueError):
            audit.review_queue(rows + rows[:1])

    def test_inconsistent_data_fails(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"data"
            shutil.copytree(audit.ROOT/"data", root)
            path = root / "margin_bins.csv"
            path.write_text(path.read_text().replace("0.10,0.20","0.11,0.20"))
            with self.assertRaises(ValueError):
                audit.build(root)

    def test_search(self):
        self.assertEqual(demo.search("final Oak archive indexed reports")[0]["pid"],"P2")
        self.assertEqual(demo.search("???"),[])
        with self.assertRaises(ValueError):
            demo.search("stem", demo.PASSAGES*2)

    def test_lexical_guard(self):
        self.assertEqual(demo.fuse(list("abcdef"),list("fedcba"),2)[-1],"a")
        with self.assertRaises(ValueError):
            demo.fuse(["a"],["X"])

    def test_wrong_unit_or_source(self):
        hit = demo.search("Oak final")[0]
        self.assertTrue(demo.verify(hit,"A",860,"reports"))
        self.assertFalse(demo.verify(hit,"B",860,"reports"))
        self.assertFalse(demo.verify(hit,"A",860,"MB"))
        self.assertFalse(demo.verify(hit,"A",60,"reports"))

    def test_no_fourth_candidate(self):
        sample = list(train.synthetic())
        self.assertEqual(len(train.prepared(sample)),120)
        for invalid in [sample[1:], sample+[sample[0]], sample+[dict(sample[0],slot=3)]]:
            with self.assertRaises(ValueError):
                train.prepared(invalid)
