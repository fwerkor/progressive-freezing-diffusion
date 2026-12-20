"""Run on CPU with the standard library to verify the reported summaries."""

import json
from pathlib import Path
from statistics import mean, stdev

results = Path(__file__).parent / "results"


def read(name):
    return json.loads((results / f"{name}.json").read_text())


def main():
    seeds = (17, 29, 43)
    for seed in seeds:
        record = read(f"test-{seed}-6000")
        assert record["seed"] == seed and record["step"] == 6000
        for method in ("all", "flat", "age"):
            row = record[method]
            net = (row["damage"] - row["repairs"]) / (4096 * 16)
            assert abs(record["initial_error"] + net - row["final_error"]) < 1e-7
    for k in ("2", "4", "8"):
        for method in ("softmax", "hazard"):
            rates = [100 * read(f"calibration-{seed}")[method][k] for seed in seeds]
            print(k, method, round(mean(rates), 2), round(stdev(rates), 2))
    for method in ("draft", "softmax", "hazard", "joint2", "joint3"):
        print(
            method,
            [
                round(mean(100 * read(f"draft-{s}")[method][k] for s in seeds), 2)
                for k in ("0.25", "0.5", "1")
            ],
        )
    for n in (8192, 65536):
        for split in ("validation", "test"):
            data = read(f"gate-{n}-{split}")
            assert data["n"] == sum(data["selections"]) == 3792
            cols = ("draft", "revise", "lookup", "gate", "ar_reference")
            for method in cols:
                m = data[method]
                delta = (m["prefix"] - data["draft"]["prefix"]) * data["n"]
                lo = m["better"] - 4 * m["worse"]
                hi = 4 * m["better"] - m["worse"]
                assert lo - 0.01 <= delta <= hi + 0.01
            print(split, n, [round(data[key]["prefix"], 4) for key in cols])


if __name__ == "__main__":
    main()
