"""An offline, synthetic illustration of evidence selection and numeric checks."""
import argparse
import re
import sqlite3
from contextlib import closing
from decimal import Decimal

# These examples are fictional. No exercise text or predictions are distributed.
PASSAGES = [
    ("P1", "A", "Oak Archive", "Trial", "The Oak archive indexed 740 reports in the pilot."),
    ("P2", "A", "Oak Archive", "Results", "The final Oak archive indexed 860 reports after review."),
    ("P3", "B", "Quartz Archive", "Results", "Quartz indexed 860 bilingual papers and 110 reports."),
    ("P4", "C", "Storage Bench", "Appendix", "The total storage budget for Oak was 860 MB."),
    ("P5", "D", "Review Time", "Results", "The median review time was 12.5 minutes."),
    ("P6", "E", "Review Rate", "Results", "The review rate reached 12.5 percent."),
]


def search(question, passages=PASSAGES, k=24):
    if not 1 <= k <= 1000:
        raise ValueError("k outside range")
    terms = list(dict.fromkeys(re.findall("[a-z0-9]+", question.lower())))
    if not terms:
        return []
    with closing(sqlite3.connect(":memory:")) as con:
        con.row_factory = sqlite3.Row
        con.execute("""CREATE VIRTUAL TABLE passages USING fts5(
            pid UNINDEXED, paper UNINDEXED, title, section, body, tokenize='porter unicode61')""")
        if len({p[0] for p in passages}) != len(passages):
            raise ValueError("Duplicate passage identifier")
        con.executemany("INSERT INTO passages VALUES (?,?,?,?,?)", passages)
        query = " OR ".join(f'"{w}"' for w in terms)
        rows = con.execute("""SELECT *, bm25(passages,0,0,1.5,1,1) AS cost
                              FROM passages WHERE passages MATCH ? ORDER BY cost, rowid LIMIT ?""",
                           (query, k))
        return [dict(r) for r in rows]


def fuse(lexical, reranked, k=5):
    """Combine ordered passage IDs, enforcing the original lexical safeguard."""
    if len(set(lexical)) != len(lexical) or sorted(lexical) != sorted(reranked) or k < 1:
        raise ValueError("Expected two permutations of unique IDs and positive k")
    cross_rank = {pid: i for i, pid in enumerate(reranked)}
    scores = {pid: 1/(12+cross_rank[pid]) + .30/(12+i) for i, pid in enumerate(lexical)}
    chosen = sorted(lexical, key=lambda pid: -scores[pid])[:k]
    if lexical and lexical[0] not in chosen:
        chosen[-1] = lexical[0]
    return chosen


def verify(hit, paper, value, unit):
    """Test local consistency only. A matching span cannot establish the full claim."""
    if not hit or hit["paper"] != paper or not unit.strip():
        return False
    target = Decimal(str(value))
    pairs = re.findall(r"(?<![\w.+-])(\d+(?:\.\d+)?)\s+([a-zA-Z]+)\b", hit["body"])
    return any(Decimal(n) == target and u.casefold() == unit.casefold() for n, u in pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="final Oak archive indexed reports")
    args = parser.parse_args()
    ranked = search(args.query)
    for row in ranked:
        print(row["pid"], row["title"], row["section"], row["body"], sep=" | ")
    if args.query == "final Oak archive indexed reports":
        lexical = [r["pid"] for r in ranked]
        order = [x for x in ["P2","P3","P1","P4","P5","P6"] if x in lexical]
        print("Fusion using an illustrative second ranking:", fuse(lexical, order, 3))
        print("Numeric span check for the example:", [r["pid"] for r in ranked
                                                        if verify(r, "A", "860", "reports")])
