"""Summarize graph replay diagnostics and paired prompt bootstrap speed ratios."""

import json
import random
import statistics as st
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results" / "full"


def read(k):
    return json.loads((root / (k + ".json")).read_text())


def rows(data):
    ref = data[0]
    assert ref["mode"] == "ar"
    rng = random.Random(177)
    for r in data:
        assert abs(r["tps"] * sum(r["seconds"]) - r["n"] * r["count"]) < 1e-4
        assert abs(r["tokens_per_call"] * sum(r["calls"]) - r["n"] * r["count"]) < 1e-4
        assert abs(st.mean(r["repeat_rows"]) - r["repeat4"]) < 1e-6
        assert abs(st.mean(r["ref_nll_rows"]) - r["ref_nll"]) < 1e-5
        assert all(6 <= c <= 48 for c in r["calls"])
        ratios = []
        for _ in range(3000):
            ix = rng.choices(range(len(r["seconds"])), k=r["n"])
            ratios.append(sum(ref["seconds"][i] for i in ix) / sum(r["seconds"][i] for i in ix))
        ratios.sort()
        print(
            r["model"],
            r["mode"],
            r["threshold"],
            round(r["tps"], 1),
            round(r["tps"] / ref["tps"], 3),
            [round(ratios[i], 3) for i in (74, 2924)],
            round(r["repeat4"], 3),
            round(r["ref_nll"], 3),
        )


if __name__ == "__main__":
    for name in ("graph-test", "graph-ar", "extended-test"):
        if (root / (name + ".json")).exists():
            rows(read(name))
