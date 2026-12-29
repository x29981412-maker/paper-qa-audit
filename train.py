"""Grouped ranking adapter for user-supplied feature files; never reads the private dataset."""
import argparse
import csv
import json
import math
import random
from pathlib import Path


def prepared(records):
    groups = {}
    for row in records:
        key = row["group"]
        index, target = int(row["slot"]), int(row["label"])
        features = [float(row["f"+str(i)]) for i in range(35)]
        if not key.strip() or index not in range(3) or target not in (0, 1) or not all(map(math.isfinite, features)):
            raise ValueError("Invalid group, slot, label or feature")
        group = groups.setdefault(key, {})
        if index in group:
            raise ValueError("Duplicate group slot")
        group[index] = (target, features)
    if len(groups) < 5 or any(set(g) != {0,1,2} for g in groups.values()):
        raise ValueError("Need at least five complete groups with three candidates each")
    return [(s, i, *g[i]) for s, g in sorted(groups.items()) for i in range(3)]


def synthetic():
    rng = random.Random(944)
    for i in range(40):
        gold = i % 3
        for j in range(3):
            features = [rng.random() for _ in range(35)]
            features[0] += .25 * (j == gold)
            yield dict(group=f"demo{i:02d}", slot=j, label=int(j == gold),
                       **{f"f{n}": v for n,v in enumerate(features)})


def train(records):
    from catboost import CatBoostRanker, Pool
    from sklearn.model_selection import GroupKFold
    import numpy as np

    rows = prepared(records)
    groups = np.arange(len(rows)) // 3
    x = np.asarray([r[3] for r in rows])
    y = np.asarray([r[2] for r in rows])
    result = []
    seen = set()
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(x,y,groups), 1):
        active = set(groups[va])
        if active & (set(groups[tr]) | seen):
            raise ValueError("Question overlap between folds")
        seen |= active
        if not (np.ptp(y[tr].reshape(-1,3), axis=1) > 0).any():
            raise ValueError("Training split has no positive-negative pair")
        ranker = CatBoostRanker(loss_function="PairLogit", depth=4, iterations=110,
                                learning_rate=.065, l2_leaf_reg=5, random_seed=944,
                                thread_count=2, allow_writing_files=False, verbose=False)
        ranker.fit(Pool(x[tr], label=y[tr], group_id=groups[tr]))
        picked = ranker.predict(x[va]).reshape(-1,3).argmax(axis=1)
        hits = y[va].reshape(-1,3)[np.arange(len(picked)),picked].sum()
        result.append(dict(fold=fold, questions=len(active), hits=int(hits)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, help="Labeled groups of three. See README.")
    args = p.parse_args()
    if args.features:
        with args.features.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        print("Synthetic demonstration only. Not the archived evaluation.")
        rows = list(synthetic())
    print(json.dumps(train(rows), indent=2))
