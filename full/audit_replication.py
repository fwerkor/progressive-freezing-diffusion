"""Audit the 96-prompt replication. Use only the Python standard library."""

import json
import random
import statistics as st
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / "results" / "full"


def paired(a, b):
    rng = random.Random(177)
    n = len(a["seconds"])
    ratios, differences = [], []
    for _ in range(5000):
        ix = rng.choices(range(n), k=n)
        ratios.append(sum(b["seconds"][j] for j in ix) / sum(a["seconds"][j] for j in ix))
        differences.append(sum(a["prefix_rows"][j] - b["prefix_rows"][j] for j in ix) / n)
    return [[round(sorted(xs)[j], 3) for j in (124, 4874)] for xs in (ratios, differences)]


def report():
    rows = json.loads((folder / "replication.json").read_text())
    assert len(rows) == 8
    ref = rows[1]
    assert ref["model"] == "runs/ar-2000"
    seen = set()
    for row in rows:
        id_ = (row["model"], row["mode"], row["threshold"])
        assert id_ not in seen
        seen.add(id_)
        assert row["n"] == 96 and row["count"] == 48
        for key in ("seconds", "calls", "prefix_rows", "ref_nll_rows", "repeat_rows"):
            assert len(row[key]) == 96
        assert all(6 <= c <= 48 for c in row["calls"])
        assert all(0 <= x <= 48 for x in row["prefix_rows"])
        assert abs(sum(row["seconds"]) * row["tps"] - 4608) < 1e-5
        assert abs(sum(row["calls"]) * row["tokens_per_call"] - 4608) < 1e-5
        for key, raw in [
            ("prefix", "prefix_rows"),
            ("repeat4", "repeat_rows"),
            ("ref_nll", "ref_nll_rows"),
        ]:
            assert abs(st.mean(row[raw]) - row[key]) < 1e-5
        print(
            *id_,
            round(row["tps"], 2),
            round(row["tps"] / ref["tps"], 3),
            round(row["prefix"], 3),
            round(row["repeat4"] * 100, 2),
            paired(row, ref),
        )
    for name in ("ar-2000", "pfd-2000", "plain-2000", "retain-2000"):
        data = json.loads((folder / (name + "-test.json")).read_text())
        assert data["windows"] == 2048
        print(
            name,
            *(
                round(x, 4)
                for x in [
                    data["causal_prefix"],
                    data["first"]["prefix"],
                    data["second"]["prefix"],
                    data["position"]["prefix"],
                ]
            ),
        )


if __name__ == "__main__":
    report()
