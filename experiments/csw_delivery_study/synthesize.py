#!/usr/bin/env python3
"""Synthesize controlled multi-accent / multi-seed stand-up clips with Qwen3-TTS."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import subprocess
import time
from pathlib import Path
import wave

import numpy as np

SAMPLE_RATE = 16000
TARGET_LUFS = -21.5
TRUE_PEAK_DB = -1.75


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_pcm16_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    arr = np.asarray(samples, dtype="<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def tempo_ffmpeg(samples_i16: np.ndarray, rate: float) -> np.ndarray:
    if abs(rate - 1.0) < 1e-4:
        return samples_i16
    import imageio_ffmpeg

    fmt = ["-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le"]
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        *fmt,
        "-i",
        "pipe:0",
        "-af",
        f"atempo={rate:.4f}",
        *fmt,
        "pipe:1",
    ]
    res = subprocess.run(
        cmd,
        check=True,
        input=samples_i16.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return np.frombuffer(res.stdout, dtype="<i2").copy()


def safe_trim(samples_i16: np.ndarray, guard_samples: int = 480) -> np.ndarray:
    mask = np.flatnonzero(np.abs(samples_i16.astype(np.float32)) > 64.0)
    if len(mask) == 0:
        return samples_i16
    start = max(0, int(mask[0]) - guard_samples)
    stop = min(len(samples_i16), int(mask[-1]) + 1 + guard_samples)
    trimmed = samples_i16[start:stop].copy()
    for view in (trimmed, trimmed[::-1]):
        if len(view) >= 120 and np.max(np.abs(view[:120].astype(np.float32))) <= 64.0:
            view[:120] = np.rint(view[:120] * np.linspace(0.0, 1.0, 120)).astype("<i2")
    return trimmed


def true_peak_db(float_audio: np.ndarray) -> float:
    from scipy.signal import resample_poly

    oversampled = resample_poly(float_audio.astype(np.float64), 4, 1)
    peak = float(np.max(np.abs(oversampled)))
    return float(20.0 * np.log10(max(peak, 1e-12)))


def normalize_lufs(samples_i16: np.ndarray) -> np.ndarray:
    import pyloudnorm as pyln

    meter = pyln.Meter(SAMPLE_RATE)
    x = samples_i16.astype(np.float64) / 32768.0
    loudness = meter.integrated_loudness(x)
    if not np.isfinite(loudness):
        return samples_i16
    gain_db = min(TARGET_LUFS - loudness, TRUE_PEAK_DB - true_peak_db(x))
    scaled = np.rint(x * 32768.0 * (10.0 ** (gain_db / 20.0)))
    scaled = np.clip(scaled, -32767, 32767)
    return scaled.astype("<i2")


def build_tasks(stimuli: dict, studies: list[str], seeds: list[int]) -> list[dict]:
    speakers = stimuli["speakers"]
    modes = stimuli["delivery_modes"]
    tasks: list[dict] = []

    if "study1" in studies:
        for item in stimuli["study1_accent_x_content"]:
            for spk_key in ("Uncle_Fu", "Dylan", "Eric"):
                spk = speakers[spk_key]
                for delivery in ("neutral", "standup"):
                    m = modes[delivery]
                    instruct = item["standup_instruct"] if m.get("instruct_use_item") else m["instruct"]
                    for seed in seeds:
                        arm = f"{spk_key}_{delivery}"
                        clip_id = f"s1__{item['item_id']}__{arm}__seed{seed}"
                        tasks.append(
                            {
                                "clip_id": clip_id,
                                "study": "study1",
                                "item_id": item["item_id"],
                                "topic": item["topic"],
                                "category": item["category"],
                                "phonological_contrast": item.get("phonological_contrast", "none"),
                                "pun_keywords": item.get("pun_keywords", []),
                                "arm": arm,
                                "speaker": spk["speaker"],
                                "dialect": spk["dialect"],
                                "delivery": delivery,
                                "seed": seed,
                                "setup": item["setup"],
                                "punchline": item["punchline"],
                                "full_text": item["setup"] + item["punchline"],
                                "instruct": instruct,
                                "pause_sec": m["pause_sec"],
                                "setup_speed": m["setup_speed"],
                                "punch_speed": m["punch_speed"],
                            }
                        )

    if "study2" in studies:
        spk = speakers["Dylan"]
        m = modes["standup"]
        for item in stimuli["study2_personal_framing"]:
            for framing in ("first_person", "third_person"):
                suffix = "first" if framing == "first_person" else "third"
                setup = item[f"setup_{suffix}"]
                punch = item[f"punchline_{suffix}"]
                for seed in seeds:
                    clip_id = f"s2__{item['pair_id']}__{framing}__seed{seed}"
                    tasks.append(
                        {
                            "clip_id": clip_id,
                            "study": "study2",
                            "item_id": item["pair_id"],
                            "topic": item["topic"],
                            "category": "personal_framing",
                            "phonological_contrast": "none",
                            "pun_keywords": [],
                            "arm": framing,
                            "speaker": spk["speaker"],
                            "dialect": spk["dialect"],
                            "delivery": "standup",
                            "seed": seed,
                            "setup": setup,
                            "punchline": punch,
                            "full_text": setup + punch,
                            "instruct": item["standup_instruct"],
                            "pause_sec": m["pause_sec"],
                            "setup_speed": m["setup_speed"],
                            "punch_speed": m["punch_speed"],
                        }
                    )

    if "study3" in studies:
        spk = speakers["Dylan"]
        m = modes["standup"]
        for item in stimuli["study3_pun_priming"]:
            for priming in ("primed", "unprimed"):
                setup = item[f"setup_{priming}"]
                punch = item["punchline"]
                for seed in seeds:
                    clip_id = f"s3__{item['pair_id']}__{priming}__seed{seed}"
                    tasks.append(
                        {
                            "clip_id": clip_id,
                            "study": "study3",
                            "item_id": item["pair_id"],
                            "topic": item["topic"],
                            "category": "pun_priming",
                            "phonological_contrast": "pun_priming",
                            "pun_keywords": item.get("pun_keywords", []),
                            "arm": priming,
                            "speaker": spk["speaker"],
                            "dialect": spk["dialect"],
                            "delivery": "standup",
                            "seed": seed,
                            "setup": setup,
                            "punchline": punch,
                            "full_text": setup + punch,
                            "instruct": item["standup_instruct"],
                            "pause_sec": m["pause_sec"],
                            "setup_speed": m["setup_speed"],
                            "punch_speed": m["punch_speed"],
                        }
                    )

    if "study4" in studies:
        m = modes["standup"]
        for item in stimuli.get("study4_real_openmic", []):
            for spk_key in ("Uncle_Fu", "Dylan", "Eric"):
                spk = speakers[spk_key]
                arm = f"{spk_key}_standup"
                for seed in seeds:
                    clip_id = f"s4__{item['item_id']}__{arm}__seed{seed}"
                    tasks.append(
                        {
                            "clip_id": clip_id,
                            "study": "study4",
                            "item_id": item["item_id"],
                            "topic": item["topic"],
                            "category": item.get("category", "real_openmic"),
                            "phonological_contrast": "none",
                            "pun_keywords": [],
                            "arm": arm,
                            "speaker": spk["speaker"],
                            "dialect": spk["dialect"],
                            "delivery": "standup",
                            "seed": seed,
                            "setup": item["setup"],
                            "punchline": item["punchline"],
                            "full_text": item["setup"] + item["punchline"],
                            "instruct": item["standup_instruct"],
                            "pause_sec": m["pause_sec"],
                            "setup_speed": m["setup_speed"],
                            "punch_speed": m["punch_speed"],
                        }
                    )

    return tasks


def load_existing_manifest(path: Path) -> dict[str, dict]:
    existing: dict[str, dict] = {}
    if not path.is_file():
        return existing
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        wav_path = path.parent / row["wav_path"]
        if wav_path.is_file() and wav_path.stat().st_size > 44:
            existing[row["clip_id"]] = row
    return existing


def synthesize_pair(net, task: dict) -> tuple[np.ndarray, float]:
    import torch
    from scipy.signal import resample_poly

    t0 = time.perf_counter()
    torch.manual_seed(task["seed"])
    np.random.seed(task["seed"])

    with torch.inference_mode():
        ys, sr = net.generate_custom_voice(
            text=[task["setup"], task["punchline"]],
            language="Chinese",
            speaker=[task["speaker"], task["speaker"]],
            instruct=[task["instruct"], task["instruct"]],
            non_streaming_mode=True,
            do_sample=True,
            top_k=50,
            temperature=0.9,
            top_p=1.0,
            repetition_penalty=1.05,
            subtalker_dosample=True,
            subtalker_top_k=50,
            subtalker_top_p=1.0,
            subtalker_temperature=0.9,
            max_new_tokens=316,
        )
    if sr != 24000 or len(ys) != 2:
        raise RuntimeError(f"Unexpected TTS output sr={sr}, len={len(ys)}")

    parts = []
    for raw, spd in zip(ys, (task["setup_speed"], task["punch_speed"])):
        if raw.ndim != 1 or not np.isfinite(raw).all():
            raise RuntimeError("Non-finite audio generated")
        y16 = resample_poly(raw.astype(np.float32), 2, 3)
        peak = float(np.max(np.abs(y16)))
        if peak > 0:
            y16 = y16 / max(1.0, peak / 0.98)
        i16 = np.clip(np.rint(y16 * 32767.0), -32767, 32767).astype("<i2")
        i16 = tempo_ffmpeg(i16, spd)
        parts.append(safe_trim(i16))

    lead = np.zeros(int(round(0.12 * SAMPLE_RATE)), dtype="<i2")
    gap = np.zeros(int(round(task["pause_sec"] * SAMPLE_RATE)), dtype="<i2")
    tail = np.zeros(int(round(0.25 * SAMPLE_RATE)), dtype="<i2")
    combined = np.concatenate([lead, parts[0], gap, parts[1], tail])
    normed = normalize_lufs(combined)
    gen_sec = time.perf_counter() - t0
    return normed, gen_sec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stimuli",
        type=Path,
        default=Path(__file__).with_name("stimuli.json"),
        help="Path to stimuli.json",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--model-dir", type=Path, help="Path to Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument(
        "--studies",
        nargs="+",
        default=["study1", "study2", "study3", "study4"],
        choices=("study1", "study2", "study3", "study4"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="Plan tasks without GPU synthesis")
    args = parser.parse_args()

    stimuli = json.loads(args.stimuli.read_text(encoding="utf-8"))
    all_tasks = build_tasks(stimuli, args.studies, args.seeds)
    if args.num_shards > 1:
        if not (0 <= args.shard_index < args.num_shards):
            raise ValueError("--shard-index must be in [0, --num-shards)")
        tasks = [t for i, t in enumerate(all_tasks) if i % args.num_shards == args.shard_index]
    else:
        tasks = all_tasks
    args.out.mkdir(parents=True, exist_ok=True)

    counts = Counter(t["study"] for t in tasks)
    print(f"Total planned synthesis tasks: {len(tasks)} (shard {args.shard_index}/{args.num_shards}) | per study: {dict(counts)}")

    if args.dry_run:
        plan_path = args.out / "dry_run_plan.jsonl"
        with plan_path.open("w", encoding="utf-8") as fh:
            for t in tasks:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        print(f"Dry-run plan written to {plan_path}")
        return

    if not args.model_dir:
        raise ValueError("--model-dir is required when not using --dry-run")

    import torch
    from qwen_tts import Qwen3TTSModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Qwen3-TTS synthesis")

    audio_dir = args.out / "wavs"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_name = f"manifest.shard_{args.shard_index}.jsonl" if args.num_shards > 1 else "manifest.jsonl"
    manifest_path = args.out / manifest_name
    existing = load_existing_manifest(manifest_path)

    net = Qwen3TTSModel.from_pretrained(
        str(args.model_dir),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    records = []
    completed = 0
    for idx, task in enumerate(tasks, 1):
        cid = task["clip_id"]
        if cid in existing:
            records.append(existing[cid])
            continue

        samples, gen_sec = synthesize_pair(net, task)
        wav_bytes = encode_pcm16_wav(samples)
        rel_wav = Path("wavs") / task["study"] / f"{cid}.wav"
        abs_wav = args.out / rel_wav
        abs_wav.parent.mkdir(parents=True, exist_ok=True)
        abs_wav.write_bytes(wav_bytes)

        duration_sec = len(samples) / SAMPLE_RATE
        rec = {
            **task,
            "wav_path": rel_wav.as_posix(),
            "duration_sec": round(duration_sec, 4),
            "gen_sec": round(gen_sec, 4),
            "rtf": round(gen_sec / max(duration_sec, 1e-6), 4),
            "sha256": sha256_bytes(wav_bytes),
        }
        records.append(rec)
        completed += 1

        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if completed % 10 == 0 or idx == len(tasks):
            print(f"[{idx}/{len(tasks)}] generated={completed} last={cid} dur={duration_sec:.2f}s rtf={rec['rtf']:.3f}")

    # Rewrite canonical ordered manifest
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Finished. Total manifest rows: {len(records)} -> {manifest_path}")


if __name__ == "__main__":
    main()
