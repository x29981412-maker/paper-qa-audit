"""Rebuild the public QA evaluation from aggregate counts, without private questions."""
from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "results" / "summary.json"


def table(folder, name, header):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != header.split():
            raise ValueError(f"{name}: wrong columns")
        data = list(rows)
    if not data:
        raise ValueError(f"{name}: empty input")
    return data


def count(r, key):
    v = int(r[key])
    if v < 0:
        raise ValueError("Negative count")
    return v


def policy_grid(bins):
    """Each bin is (low, high]. Only exact published boundaries can be replayed."""
    stable = [r for r in bins if r["bin"] == "unchanged"]
    if len(stable) != 1 or any(count(stable[0], k) for k in ("fixed", "broken")):
        raise ValueError("Inconsistent unchanged group")
    intervals = sorted((r for r in bins if r["bin"] != "unchanged"),
                       key=lambda r: Decimal(r["low_exclusive"]))
    last = Decimal("-Infinity")
    for row in intervals:
        left, right = Decimal(row["low_exclusive"]), Decimal(row["high_inclusive"])
        if left != last or right <= left:
            raise ValueError("Threshold bins overlap or have a gap")
        last = right
    if last != Decimal("Infinity"):
        raise ValueError("Missing tail")
    totals = lambda group: {k: sum(count(r, k) for r in group)
                            for k in ("kept", "fixed", "broken", "missed")}
    all_rows = totals(bins)
    if sum(all_rows.values()) != 100:
        raise ValueError("Expected 100 questions")
    result = []
    for index, row in enumerate(intervals[1:], 1):
        counts = totals(intervals[index:])
        result.append(dict(threshold=row["low_exclusive"], changes=sum(counts.values()),
                           fixed=counts["fixed"], broken=counts["broken"],
                           net=counts["fixed"]-counts["broken"]))
    return result


def build(folder=ROOT / "data"):
    ranks = table(folder, "rank_folds", "fold questions reader_a reader_b reader_c picked")
    choices = table(folder, "choice", "correct_options questions picked_correct")
    retrieval = table(folder, "retrieval", "k kept gained lost missed")
    margins = table(folder, "margin_bins", "bin low_exclusive high_inclusive kept fixed broken missed")
    if sorted(int(r["fold"]) for r in ranks) != [1, 2, 3, 4, 5]:
        raise ValueError("Expected five distinct folds")
    for r in ranks:
        if count(r, "questions") != 20 or any(count(r, k) > 20 for k in ("reader_a","reader_b","reader_c","picked")):
            raise ValueError("Invalid fold size or score")
    ranking = {k: sum(count(r, k) for r in ranks)
               for k in ("questions", "reader_a", "reader_b", "reader_c", "picked")}
    if sorted(count(r,"correct_options") for r in choices) != [0, 1, 2, 3]:
        raise ValueError("Incomplete choice histogram")
    for r in choices:
        hits, n, k = count(r, "picked_correct"), count(r, "questions"), count(r, "correct_options")
        if hits > n or (k == 0 and hits) or (k == 3 and hits != n):
            raise ValueError("Impossible choice count")
    if (sum(int(r["questions"]) for r in choices) != ranking["questions"]
            or sum(int(r["picked_correct"]) for r in choices) != ranking["picked"]
            or sum(int(r["questions"])*int(r["correct_options"]) for r in choices)
            != sum(ranking[k] for k in ("reader_a", "reader_b", "reader_c"))):
        raise ValueError("Cross-table mismatch")
    mixed = [r for r in choices if int(r["correct_options"]) in (1, 2)]
    ranking["mixed_questions"] = sum(int(r["questions"]) for r in mixed)
    ranking["mixed_picked"] = sum(int(r["picked_correct"]) for r in mixed)
    if sorted(int(r["k"]) for r in retrieval) != [1,5]:
        raise ValueError("Expected top 1 and top 5")
    coverage = []
    for r in sorted(retrieval, key=lambda z:int(z["k"])):
        keep, gain, loss, miss = (count(r,k) for k in ("kept","gained","lost","missed"))
        if keep + gain + loss + miss != 100:
            raise ValueError("Invalid paired retrieval totals")
        coverage.append(dict(k=int(r["k"]), before=keep+loss, after=keep+gain, gained=gain, lost=loss))
    if any(coverage[0][k] > coverage[1][k] for k in ("before", "after")):
        raise ValueError("Top 1 cannot exceed top 5")
    return dict(retrieval=coverage, ranker=ranking, replay=policy_grid(margins))


def review_queue(records, threshold="0.10"):
    """No gold labels. Only changed answers that clear the strict margin go to review."""
    limit = Decimal(threshold)
    if not limit.is_finite():
        raise ValueError("Expected a finite threshold")
    seen, queue = set(), []
    normalize = lambda text: " ".join(text.casefold().split())
    for row in records:
        key, top, base = row["id"], row["candidate"], row["current"]
        delta = Decimal(str(row["candidate_score"])) - Decimal(str(row["current_score"]))
        if not key or key in seen or not delta.is_finite() or not top.strip() or not base.strip():
            raise ValueError("Duplicate ID, empty text or invalid margin")
        seen.add(key)
        if delta > limit and normalize(top) != normalize(base):
            queue.append((key, delta))
    return sorted(queue, key=lambda x:(-x[1], x[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--queue", type=Path, help="Use your own local CSV to create a review queue")
    parser.add_argument("--threshold", default="0.10")
    args = parser.parse_args()
    if args.queue:
        with args.queue.open(encoding="utf-8-sig", newline="") as f:
            for key, margin in review_queue(csv.DictReader(f), args.threshold):
                print(key, margin, sep="\t")
        return
    result = build()
    if args.check and result != json.loads(SNAPSHOT.read_text(encoding="utf-8")):
        raise SystemExit("Published results do not match input tables")
    if args.write:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("Coverage", result["retrieval"])
    print("Grouped out-of-fold", result["ranker"])
    for row in result["replay"]:
        print("Counterfactual", row)


if __name__ == "__main__":
    main()
