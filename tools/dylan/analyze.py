"""Recompute paired effects from the included observation tables, without a judge API."""

import argparse
import csv
import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean
import wave

import numpy as np
from prepare import obtain, require

DATA = Path(__file__).with_name("data")
PROOF = "OpenMic-Dylan-evidence.zip"


def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def ci(values):
    x = np.asarray(values, dtype=float)
    require(len(x) and np.isfinite(x).all(), "empty or invalid sample")
    rng = np.random.default_rng(121911)
    lo, hi = np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])
    return f"{x.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]"


def flip(values):
    magnitudes = [abs(x) for x in values if abs(x) > 1e-9]
    sums = np.array([0.0])
    for v in magnitudes:
        sums = np.r_[sums + v, sums - v]
    return np.mean(abs(sums) >= abs(sum(values)) - 1e-9)


def summarize(dataset, name, arms, fields):
    for field in fields:
        pairs = defaultdict(dict)
        for r in dataset:
            key = r["topic"], r["story"], r.get("seed"), r.get("slot")
            require(r["arm"] not in pairs[key], key)
            pairs[key][r["arm"]] = float(r[field])
        story = defaultdict(list)
        for (topic, item, _, _), table in pairs.items():
            require(set(table) == set(arms), "unpaired " + item)
            story[topic, item].append([table[a] for a in arms])
        topics = defaultdict(list)
        for (topic, _), scores in story.items():
            topics[topic].append(np.mean(scores, axis=0))
        control, trial = np.stack([np.mean(t, axis=0) for t in topics.values()]).T
        delta = trial - control
        print(
            name,
            field,
            f"pairs/stories/topics={len(pairs)}/{len(story)}/{len(topics)}",
            ci(control),
            "->",
            ci(trial),
            "delta",
            ci(delta),
            f"p={flip(delta):.6f}",
        )


def development():
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows("dev"):
        groups[int(row["epoch"])][row["group"]].append(float(row["cut"]))
    base = sorted(groups[0])
    for epoch in (0, 1, 2):
        require(base == sorted(groups[epoch]), "unequal dev groups")
        print("dev", epoch, len(base), "texts", ci([mean(groups[epoch][g]) for g in base]))


def pcm(buf):
    with wave.open(io.BytesIO(buf), "rb") as f:
        require((f.getframerate(), f.getsampwidth(), f.getnchannels()) == (16000, 2, 1), "WAV")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")


def verify(team, acoustic, scores):
    obtain(team, "share", True, PROOF)
    with zipfile.ZipFile(team / PROOF) as z:
        index = {}
        for row in acoustic + scores:
            data = z.read(row["file"])
            require(hashlib.sha256(data).hexdigest() == row["sha"], row["file"])
            if row.get("experiment") in ("r1", "full"):
                index.setdefault((row["experiment"], row["story"]), {})[row["arm"]] = pcm(data)
        duration, change = [], []
        for (kind, story), signals in index.items():
            before, after = signals["g200"], signals["g110"]
            require(np.array_equal(before[before != 0], after[after != 0]), story)
            if kind == "full":
                duration.append(len(after) / 16000)
                change.append((len(after) - len(before)) / 16000)
        print("full seconds", ci(duration), "delta", ci(change))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", type=Path, help="Also verify archived WAVs")
    args = parser.parse_args()
    acoustic, scores = rows("acoustic"), rows("listening")
    if args.share:
        verify(args.share, acoustic, scores)
    development()
    groups = rows("heldout")
    require(sum(int(r["n"]) for r in groups) == 110 and len(groups) == 29, "heldout")
    control, trial = [np.array([float(r[arm]) for r in groups]) for arm in ("native", "dylan")]
    print("heldout alt - cut", ci(control), "->", ci(trial), "delta", ci(trial - control))
    for r in acoustic:
        require(abs(float(r["S"]) - float(r["target"]) + float(r["off"])) < 1e-6, r["file"])
    summarize(acoustic, "r2", ("native", "dylan"), ["S", "cer"])
    for name in ("r2", "r1", "full"):
        arms = ("native", "dylan") if name == "r2" else ("g200", "g110")
        summarize(
            [r for r in scores if r["experiment"] == name],
            name,
            arms,
            ["H", "D", "Q", "pauseFit", "emphasis", "emotion"],
        )


if __name__ == "__main__":
    main()
