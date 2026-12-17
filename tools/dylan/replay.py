"""CPU replay of the release archive. Live generation never imports this module."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from openmic.dylan import plan
from openmic.dylan_audio import Checks, assemble, pcm_bytes
from prepare import ROOT, obtain, require

DEMO = "OpenMic-Dylan-demo.zip"


def replay(team, destination, check_root=None):
    obtain(team, "share", True, DEMO)
    checks = Checks(check_root / "checks") if check_root else None
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(team / DEMO) as z:
        index = json.loads(z.read("takes.json"))
        topics = json.loads(z.read("topics.json"))
        count = 0
        drift = []
        if checks:
            # Keep historical call order. FA state and float rounding can move one frame.
            order = sorted(index, key=lambda k: index[k]["name"])
            lookup = {
                topic + "_" + j["key"]: j
                for topic in topics
                for j in plan(
                    (ROOT / "examples/jyb_run_02" / (topic + ".txt")).read_text(
                        encoding="utf-8-sig"
                    )
                )["jobs"]
            }
            for key in order:
                record = index[key]
                job = lookup[key.split("/")[0]]
                raw = z.read("raw/" + key + ".flac")
                require(hashlib.sha256(raw).hexdigest() == record["input"], key)
                actual, y = checks.process(job, raw, record["name"], record["seed"])
                for field in (
                    "ok",
                    "edge",
                    "asr",
                    "asr2",
                    "errors",
                    "phone_errors",
                    "base_accepted",
                ):
                    require(actual[field] == record[field], (key, field))
                require(hashlib.sha256(pcm_bytes(y)).hexdigest() == record["wav"], key)
                require(len(actual["w"]) == len(record["w"]), key)
                drift.append(
                    max(
                        abs(x[t] - v[t])
                        for x, v in zip(actual["w"], record["w"])
                        for t in ("start", "end")
                    )
                )
            print("Fresh QA", len(drift), "takes, maximum alignment shift (ms)", max(drift) * 1000)
        # Replay uses the recorded timing for sample-exact splice points.
        for topic, title in topics.items():
            script = ROOT / "examples/jyb_run_02" / (topic + ".txt")
            schedule = plan(script.read_text(encoding="utf-8-sig"))
            takes = defaultdict(list)
            for job in schedule["jobs"]:
                prefix = topic + "_" + job["key"] + "/"
                for key, record in index.items():
                    if not key.startswith(prefix):
                        continue
                    count += 1
                    y, sr = sf.read(io.BytesIO(z.read("takes/" + key + ".wav")), dtype="int16")
                    require(sr == 16000, key)
                    require(hashlib.sha256(pcm_bytes(y)).hexdigest() == index[key]["wav"], key)
                    takes[job["key"]].append((record, y))
            audio, report, subs = assemble(schedule, takes)
            reference = z.read("demo/" + title + ".wav")
            require(audio == reference, title + " audio")
            expected = z.read("demo/" + title + ".srt").decode("utf-8-sig")
            require(
                subs.strip().splitlines() == expected.strip().splitlines(), title + " subtitles"
            )
            (destination / (title + ".wav")).write_bytes(audio)
            (destination / (title + ".srt")).write_bytes(subs.encode("utf8"))
            (destination / (title + ".json")).write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
            )
            # A duration contrast changes only the exact-zero part of the track.
            for job in schedule["jobs"]:
                job["gap"] = job["before"] if job["before"] == 2 else job["gap"]
            original, _, _ = assemble(schedule, takes)
            a = sf.read(io.BytesIO(audio), dtype="int16")[0]
            b = sf.read(io.BytesIO(original), dtype="int16")[0]
            require(np.array_equal(a[a != 0], b[b != 0]), title)
            print(topic, report["seconds"], "s", "review", report["review"], report["sha256"])
        require(count == len(index), "unused takes")
        print("Verified", count, "takes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/dylan-replay")
    parser.add_argument("--recheck", type=Path, help="Dylan root with checks for full FLAC replay")
    args = parser.parse_args()
    replay(args.share, args.out, args.recheck)
