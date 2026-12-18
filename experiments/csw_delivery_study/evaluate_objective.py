#!/usr/bin/env python3
"""Compute objective prosody, pause, ASR CER, and pun-keyword fidelity metrics."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    from pypinyin import Style, lazy_pinyin
except ImportError:
    Style = None
    lazy_pinyin = None

SAMPLE_RATE = 16000


def han_only(text: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff]", text)).translate(
        str.maketrans("她它地得", "他他的的")
    )


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def estimate_f0_autocorr(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    frame_len = int(0.04 * sr)
    hop = int(0.01 * sr)
    min_lag = int(sr / 360.0)
    max_lag = int(sr / 75.0)
    window = np.hanning(frame_len)
    f0_vals = []
    for start in range(0, max(1, len(y) - frame_len), hop):
        frame = y[start : start + frame_len]
        if len(frame) < frame_len:
            break
        rms = float(np.sqrt(np.mean(frame**2)))
        if rms < 0.015:
            continue
        xw = frame * window
        ac = np.correlate(xw, xw, mode="full")[frame_len - 1 :]
        if ac[0] <= 1e-8:
            continue
        seg = ac[min_lag : max_lag + 1]
        if len(seg) == 0:
            continue
        peak_idx = int(np.argmax(seg))
        if seg[peak_idx] / ac[0] < 0.38:
            continue
        lag = min_lag + peak_idx
        f0_vals.append(sr / lag)
    return np.asarray(f0_vals, dtype=np.float64)


def compute_acoustics(y: np.ndarray, full_text: str, sr: int = SAMPLE_RATE) -> dict:
    hop = int(0.01 * sr)
    frame_len = int(0.025 * sr)
    rms_list = []
    for start in range(0, max(1, len(y) - frame_len), hop):
        frame = y[start : start + frame_len]
        rms_list.append(float(np.sqrt(np.mean(frame**2) + 1e-12)))
    rms_arr = np.asarray(rms_list, dtype=np.float64)
    rms_db = 20.0 * np.log10(np.maximum(rms_arr, 1e-6))

    active = rms_arr > 0.012
    active_sec = max(float(np.sum(active)) * 0.01, 0.1)
    han_chars = len(han_only(full_text))
    speech_rate_cps = han_chars / active_sec

    active_db = rms_db[active] if np.any(active) else rms_db
    rms_dr_db = float(np.percentile(active_db, 95) - np.percentile(active_db, 10))

    # Detect longest internal pause in the middle 20%..85% of the clip
    n_frames = len(active)
    lo = int(0.15 * n_frames)
    hi = int(0.88 * n_frames)
    max_pause_frames = 0
    cur = 0
    for flag in active[lo:hi]:
        if not flag:
            cur += 1
            if cur > max_pause_frames:
                max_pause_frames = cur
        else:
            cur = 0
    measured_pause_sec = max_pause_frames * 0.01

    f0 = estimate_f0_autocorr(y, sr)
    if len(f0) >= 5:
        f0_med = float(np.median(f0))
        st = 12.0 * np.log2(np.maximum(f0, 1.0) / max(f0_med, 1.0))
        f0_std_st = float(np.std(st))
        f0_iqr_st = float(np.percentile(st, 75) - np.percentile(st, 25))
    else:
        f0_med, f0_std_st, f0_iqr_st = 0.0, 0.0, 0.0

    return {
        "f0_median_hz": round(f0_med, 2),
        "f0_std_st": round(f0_std_st, 3),
        "f0_iqr_st": round(f0_iqr_st, 3),
        "rms_dynamic_range_db": round(rms_dr_db, 3),
        "speech_rate_cps": round(speech_rate_cps, 3),
        "measured_pause_sec": round(measured_pause_sec, 3),
    }


def load_asr_recognizers(checks_dir: Path):
    import sherpa_onnx as so

    sense = checks_dir / "sense"
    para = checks_dir / "para"
    rec_sense = so.OfflineRecognizer.from_sense_voice(
        model=str(sense / "model.int8.onnx"),
        tokens=str(sense / "tokens.txt"),
        language="zh",
        use_itn=False,
        num_threads=3,
        provider="cpu",
    )
    rec_para = so.OfflineRecognizer.from_paraformer(
        paraformer=str(para / "model.int8.onnx"),
        tokens=str(para / "tokens.txt"),
        num_threads=3,
    )
    return rec_sense, rec_para


def run_asr(rec, y: np.ndarray, sr: int = SAMPLE_RATE) -> str:
    stream = rec.create_stream()
    stream.accept_waveform(sr, y.astype(np.float32))
    rec.decode_stream(stream)
    return stream.result.text.strip()


def score_pun_keywords(keywords: list[str], hyp_a: str, hyp_b: str) -> tuple[float | None, float | None]:
    if not keywords:
        return None, None
    ha, hb = han_only(hyp_a), han_only(hyp_b)
    char_hits = 0
    pinyin_hits = 0
    pa = set(lazy_pinyin(ha, style=Style.TONE3, neutral_tone_with_five=True)) if lazy_pinyin else set()
    pb = set(lazy_pinyin(hb, style=Style.TONE3, neutral_tone_with_five=True)) if lazy_pinyin else set()

    for kw in keywords:
        kclean = han_only(kw)
        if not kclean:
            continue
        if kclean in ha or kclean in hb:
            char_hits += 1
        if lazy_pinyin is not None:
            kp = lazy_pinyin(kclean, style=Style.TONE3, neutral_tone_with_five=True)
            # Check contiguous tonal syllable match or all syllables present
            pa_str = " ".join(lazy_pinyin(ha, style=Style.TONE3, neutral_tone_with_five=True))
            pb_str = " ".join(lazy_pinyin(hb, style=Style.TONE3, neutral_tone_with_five=True))
            k_str = " ".join(kp)
            if k_str in pa_str or k_str in pb_str or (len(kp) == 1 and (kp[0] in pa or kp[0] in pb)):
                pinyin_hits += 1

    denom = max(len([k for k in keywords if han_only(k)]), 1)
    char_recall = round(char_hits / denom, 4)
    pinyin_recall = round(pinyin_hits / denom, 4) if lazy_pinyin is not None else None
    return char_recall, pinyin_recall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest.jsonl")
    parser.add_argument("--out-dir", type=Path, help="Output directory (defaults to manifest parent)")
    parser.add_argument("--checks-dir", type=Path, help="Path containing sense/ and para/ sherpa-onnx models")
    parser.add_argument("--skip-asr", action="store_true", help="Compute acoustic prosody metrics only")
    args = parser.parse_args()

    out_dir = args.out_dir or args.manifest.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    recognizers = None
    if not args.skip_asr:
        if not args.checks_dir:
            raise ValueError("Provide --checks-dir or pass --skip-asr")
        recognizers = load_asr_recognizers(args.checks_dir)

    results = []
    for idx, row in enumerate(rows, 1):
        wav_path = args.manifest.parent / row["wav_path"]
        y, sr = sf.read(str(wav_path), dtype="float32")
        if y.ndim > 1:
            y = y[:, 0]
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {sr} for {wav_path}")

        acoustics = compute_acoustics(y, row["full_text"], sr)
        asr_fields: dict = {
            "cer_sense": None,
            "cer_para": None,
            "cer_mean": None,
            "pun_char_recall": None,
            "pun_pinyin_recall": None,
            "hyp_sense": "",
            "hyp_para": "",
        }
        if recognizers is not None:
            rec_s, rec_p = recognizers
            hyp_s = run_asr(rec_s, y, sr)
            hyp_p = run_asr(rec_p, y, sr)
            ref = han_only(row["full_text"])
            cer_s = edit_distance(ref, han_only(hyp_s)) / max(len(ref), 1)
            cer_p = edit_distance(ref, han_only(hyp_p)) / max(len(ref), 1)
            p_char, p_pin = score_pun_keywords(row.get("pun_keywords", []), hyp_s, hyp_p)
            asr_fields = {
                "cer_sense": round(cer_s, 4),
                "cer_para": round(cer_p, 4),
                "cer_mean": round((cer_s + cer_p) / 2.0, 4),
                "pun_char_recall": p_char,
                "pun_pinyin_recall": p_pin,
                "hyp_sense": hyp_s,
                "hyp_para": hyp_p,
            }

        merged = {
            "clip_id": row["clip_id"],
            "study": row["study"],
            "item_id": row["item_id"],
            "topic": row["topic"],
            "category": row["category"],
            "phonological_contrast": row.get("phonological_contrast", "none"),
            "arm": row["arm"],
            "speaker": row["speaker"],
            "dialect": row["dialect"],
            "delivery": row["delivery"],
            "seed": row["seed"],
            "duration_sec": row.get("duration_sec"),
            "rtf": row.get("rtf"),
            **acoustics,
            **asr_fields,
        }
        results.append(merged)
        if idx % 30 == 0 or idx == len(rows):
            print(f"[{idx}/{len(rows)}] processed {row['clip_id']}")

    jsonl_out = out_dir / "objective_metrics.jsonl"
    csv_out = out_dir / "objective_metrics.csv"
    with jsonl_out.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if results:
        fieldnames = list(results[0].keys())
        with csv_out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    print(f"Wrote {len(results)} rows -> {csv_out}")


if __name__ == "__main__":
    main()
