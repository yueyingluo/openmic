"""Check the published contrasts without private drafts, ratings or model weights."""
import csv
import json
from fractions import Fraction
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def contrast(*histograms):
    n = sum(sum(h.values()) for h in histograms)
    total = sum(Fraction(k) * count for h in histograms for k, count in h.items())
    return n, float(total / n)


def main():
    data = json.loads((HERE / "contrasts.json").read_text(encoding="utf-8"))
    batches = list(data["CCL"].values())
    n, effect = contrast(*batches)
    assert n == 65 and round(100 * effect, 1) == 32.6
    print(f"CCL: {n} comparable setups, {effect:+.1%}")
    passed = data["both_pass"]
    for other in ["A", "E"]:
        n, effect = contrast(data["V-" + other])
        assert n == 50 and isclose(effect, (passed["V"] - passed[other]) / n)
        print(f"V vs {other}: {effect:+.1%} ({passed['V']} vs {passed[other]} of {n})")

    with (HERE / "listening-means.csv").open(encoding="utf-8", newline="") as f:
        means = {(r["version"], int(r["pause"])): float(r["H"]) for r in csv.DictReader(f)}
    a, b, c, d = [means[v, t] for v in ("standard", "linked") for t in (200, 800)]
    rewrite = (c + d - a - b) / 2
    pause = (b + d - a - c) / 2
    assert round(rewrite, 2) == 1.08 and round(pause, 2) == 0.08
    print(f"Mean H change: rewrite {rewrite:+.2f}, longer pause {pause:+.2f}")

    results = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    check = json.loads((HERE / "controls.json").read_text(encoding="utf-8"))
    summary = check["CCL_label_minus_semantic"]
    scores = results["CCL"]
    delta = scores["annotated"]["pair"] - scores["semantic"]["pair"]
    assert isclose(delta, summary["mean_gap"])
    assert scores["annotated"]["pair_groups"] == summary["topics"] == 39
    lo, hi = summary["paired_95"]
    print(f"CCL pair accuracy change: {delta:+.1%} [{lo:+.1%}, {hi:+.1%}]")


if __name__ == "__main__":
    main()
