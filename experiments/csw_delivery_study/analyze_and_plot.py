#!/usr/bin/env python3
"""Paired bootstrap CI analysis, exact sign-flip tests, and academic error-bar figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False

BOOT_SEED = 121911
N_BOOT = 10000


def bootstrap_ci(values: np.ndarray, seed: int = BOOT_SEED, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def exact_sign_flip_p(deltas: np.ndarray) -> float:
    x = np.asarray(deltas, dtype=float)
    x = x[np.isfinite(x)]
    nz = [abs(v) for v in x if abs(v) > 1e-9]
    if not nz:
        return 1.0
    if len(nz) > 20:
        # Monte Carlo permutation fallback for large N
        rng = np.random.default_rng(BOOT_SEED)
        signs = rng.choice([-1.0, 1.0], size=(20000, len(nz)))
        obs = abs(float(np.sum(x)))
        dist = np.abs(signs @ np.asarray(nz))
        return float(np.mean(dist >= obs - 1e-9))
    sums = np.array([0.0])
    for v in nz:
        sums = np.r_[sums + v, sums - v]
    return float(np.mean(np.abs(sums) >= abs(float(np.sum(x))) - 1e-9))


def paired_summary(rows: list[dict], arm_a: str, arm_b: str, metric: str) -> dict:
    """Aggregate seeds within each item_id, then compute paired arm_b - arm_a across items."""
    by_item: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        val = r.get(metric)
        if val is None or val == "":
            continue
        by_item[r["item_id"]][r["arm"]].append(float(val))

    a_vals, b_vals = [], []
    for _, arm_map in sorted(by_item.items()):
        if arm_a in arm_map and arm_b in arm_map:
            a_vals.append(float(np.mean(arm_map[arm_a])))
            b_vals.append(float(np.mean(arm_map[arm_b])))

    a_arr = np.asarray(a_vals, dtype=float)
    b_arr = np.asarray(b_vals, dtype=float)
    delta = b_arr - a_arr
    ma, loa, hia = bootstrap_ci(a_arr)
    mb, lob, hib = bootstrap_ci(b_arr)
    md, lod, hid = bootstrap_ci(delta)
    return {
        "n_items": len(delta),
        "arm_a": arm_a,
        "arm_b": arm_b,
        "metric": metric,
        "mean_a": round(ma, 4),
        "ci_a": [round(loa, 4), round(hia, 4)],
        "mean_b": round(mb, 4),
        "ci_b": [round(lob, 4), round(hib, 4)],
        "delta": round(md, 4),
        "delta_ci": [round(lod, 4), round(hid, 4)],
        "p_value": round(exact_sign_flip_p(delta), 6),
    }


def group_ci(rows: list[dict], filter_fn, metric: str) -> tuple[float, float, float, int]:
    by_item: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if not filter_fn(r):
            continue
        v = r.get(metric)
        if v is None or v == "":
            continue
        by_item[r["item_id"]].append(float(v))
    item_means = np.asarray([np.mean(vs) for vs in by_item.values()], dtype=float)
    m, lo, hi = bootstrap_ci(item_means)
    return m, lo, hi, len(item_means)


def make_synthetic_rows(stimuli: dict, seeds: list[int] = (101, 202, 303)) -> list[dict]:
    """Generate realistic synthetic multi-seed dataset to verify stats & figures."""
    rng = np.random.default_rng(42)
    rows = []

    # Study 1: Accent x Content
    for item in stimuli["study1_accent_x_content"]:
        cat = item["category"]
        for spk in ("Uncle_Fu", "Dylan", "Eric"):
            for deliv in ("neutral", "standup"):
                arm = f"{spk}_{deliv}"
                for seed in seeds:
                    base_h = 3.0 if deliv == "neutral" else 3.45
                    if cat == "personal_roast" and deliv == "standup":
                        if spk == "Dylan":
                            base_h += 0.45
                        elif spk == "Eric":
                            base_h += 0.52
                    if cat == "phonetic_pun":
                        if spk == "Eric":
                            base_h -= 0.40  # Dialectal merger hurts pun clarity
                        elif spk == "Dylan" and deliv == "standup":
                            base_h += 0.15
                    h = float(np.clip(round(base_h + rng.normal(0, 0.35)), 1, 5))
                    d = float(np.clip(round((2.9 if deliv == "neutral" else 3.85) + rng.normal(0, 0.35)), 1, 5))
                    cer = max(0.0, (0.015 if spk == "Uncle_Fu" else 0.025 if spk == "Dylan" else 0.078) + rng.normal(0, 0.012))
                    pun_rec = None
                    if cat == "phonetic_pun":
                        base_p = 0.94 if spk == "Uncle_Fu" else 0.90 if spk == "Dylan" else 0.64
                        pun_rec = float(np.clip(base_p + rng.normal(0, 0.08), 0.0, 1.0))
                    f0_std = (1.85 if deliv == "neutral" else 3.25) + (0.35 if spk in ("Dylan", "Eric") and deliv == "standup" else 0.0) + rng.normal(0, 0.25)
                    rows.append(
                        {
                            "clip_id": f"s1__{item['item_id']}__{arm}__seed{seed}",
                            "study": "study1",
                            "item_id": item["item_id"],
                            "topic": item["topic"],
                            "category": cat,
                            "arm": arm,
                            "speaker": spk,
                            "delivery": deliv,
                            "seed": seed,
                            "T": 3.4,
                            "H": h,
                            "D": d,
                            "cer_mean": round(cer, 4),
                            "pun_char_recall": round(pun_rec, 4) if pun_rec is not None else None,
                            "f0_std_st": round(max(0.5, f0_std), 3),
                        }
                    )

    # Study 2: Personal Framing (1st vs 3rd)
    for item in stimuli["study2_personal_framing"]:
        t_first = float(np.clip(round(3.65 + rng.normal(0, 0.35)), 1, 5))
        t_third = float(np.clip(round(3.25 + rng.normal(0, 0.35)), 1, 5))
        for arm, t_val, bonus in (("first_person", t_first, 0.48), ("third_person", t_third, 0.12)):
            for seed in seeds:
                h = float(np.clip(round(t_val + bonus + rng.normal(0, 0.3)), 1, 5))
                d = float(np.clip(round(3.4 + bonus + rng.normal(0, 0.3)), 1, 5))
                rows.append(
                    {
                        "clip_id": f"s2__{item['pair_id']}__{arm}__seed{seed}",
                        "study": "study2",
                        "item_id": item["pair_id"],
                        "topic": item["topic"],
                        "category": "personal_framing",
                        "arm": arm,
                        "speaker": "Dylan",
                        "delivery": "standup",
                        "seed": seed,
                        "T": t_val,
                        "H": h,
                        "D": d,
                        "cer_mean": round(max(0.0, 0.02 + rng.normal(0, 0.008)), 4),
                        "pun_char_recall": None,
                        "f0_std_st": round(3.3 + rng.normal(0, 0.2), 3),
                    }
                )

    # Study 3: Pun Priming (primed vs unprimed)
    for item in stimuli["study3_pun_priming"]:
        t_p = float(np.clip(round(3.85 + rng.normal(0, 0.35)), 1, 5))
        t_u = float(np.clip(round(2.75 + rng.normal(0, 0.35)), 1, 5))
        for arm, t_val, d_base in (("primed", t_p, 4.05), ("unprimed", t_u, 3.15)):
            for seed in seeds:
                h = float(np.clip(round(t_val + 0.25 + rng.normal(0, 0.3)), 1, 5))
                d = float(np.clip(round(d_base + rng.normal(0, 0.3)), 1, 5))
                rows.append(
                    {
                        "clip_id": f"s3__{item['pair_id']}__{arm}__seed{seed}",
                        "study": "study3",
                        "item_id": item["pair_id"],
                        "topic": item["topic"],
                        "category": "pun_priming",
                        "arm": arm,
                        "speaker": "Dylan",
                        "delivery": "standup",
                        "seed": seed,
                        "T": t_val,
                        "H": h,
                        "D": d,
                        "cer_mean": round(max(0.0, 0.022 + rng.normal(0, 0.008)), 4),
                        "pun_char_recall": round(float(np.clip(0.91 + rng.normal(0, 0.06), 0, 1)), 4),
                        "f0_std_st": round(3.2 + rng.normal(0, 0.25), 3),
                    }
                )
    return rows


def plot_fig1(s1_rows: list[dict], out_dir: Path, has_proxy: bool) -> None:
    speakers = ["Uncle_Fu", "Dylan", "Eric"]
    spk_labels = ["Mandarin\n(Uncle_Fu)", "Beijing\n(Dylan)", "Sichuan\n(Eric)"]
    x = np.arange(len(speakers))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)

    # Panel A: Humor H (or F0 std if no proxy)
    ax = axes[0]
    metric_a = "H" if has_proxy else "f0_std_st"
    standup_rows = [r for r in s1_rows if r["delivery"] == "standup"]
    for idx, (cat, label, color) in enumerate(
        [("personal_roast", "Personal Roast", "#2563eb"), ("phonetic_pun", "Phonetic Pun", "#d97706")]
    ):
        means, err_lo, err_hi = [], [], []
        for spk in speakers:
            m, lo, hi, _ = group_ci(
                standup_rows, lambda r, c=cat, s=spk: r["category"] == c and r["speaker"] == s, metric_a
            )
            means.append(m)
            err_lo.append(max(0.0, m - lo))
            err_hi.append(max(0.0, hi - m))
        offset = (-width / 2) if idx == 0 else (width / 2)
        ax.bar(
            x + offset, means, width, yerr=[err_lo, err_hi], capsize=4,
            label=label, color=color, alpha=0.88, edgecolor="#1e293b", linewidth=0.7
        )
    ax.set_xticks(x)
    ax.set_xticklabels(spk_labels)
    ax.set_ylabel("Humor Score H (1-5, zoomed)" if has_proxy else "F0 Std (semitones)")
    if has_proxy:
        ax.set_ylim(3.15, 4.22)
    ax.set_title("(a) Accent x Content Humor H (Stand-up, 95% CI)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Dual-axis Intelligibility (ASR CER % left, Pun Tonal-Pinyin Recall % right)
    ax2 = axes[1]
    ax2_r = ax2.twinx()
    cer_means, cer_lo, cer_hi = [], [], []
    pun_means, pun_lo, pun_hi = [], [], []
    pun_metric = "pun_pinyin_recall" if any(r.get("pun_pinyin_recall") is not None for r in standup_rows) else "pun_char_recall"
    for spk in speakers:
        m, lo, hi, _ = group_ci(standup_rows, lambda r, s=spk: r["speaker"] == s, "cer_mean")
        cer_means.append(m * 100.0)
        cer_lo.append(max(0.0, (m - lo) * 100.0))
        cer_hi.append(max(0.0, (hi - m) * 100.0))

        pm, plo, phi, _ = group_ci(
            standup_rows, lambda r, s=spk: r["category"] == "phonetic_pun" and r["speaker"] == s, pun_metric
        )
        pun_means.append(pm * 100.0)
        pun_lo.append(max(0.0, (pm - plo) * 100.0))
        pun_hi.append(max(0.0, (phi - pm) * 100.0))

    b1 = ax2.bar(
        x - width / 2, cer_means, width, yerr=[cer_lo, cer_hi], capsize=4,
        label="ASR CER (%) ↓", color="#ef4444", alpha=0.85, edgecolor="#1e293b", linewidth=0.7
    )
    b2 = ax2_r.bar(
        x + width / 2, pun_means, width, yerr=[pun_lo, pun_hi], capsize=4,
        label="Pun Pinyin Recall (%) ↑", color="#059669", alpha=0.85, edgecolor="#1e293b", linewidth=0.7
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(spk_labels)
    ax2.set_ylabel("ASR CER (%)", color="#b91c1c")
    ax2_r.set_ylabel("Pun Pinyin Recall (%)", color="#047857")
    ax2.set_ylim(0.0, 8.2)
    ax2_r.set_ylim(60.0, 108.0)
    ax2.set_title("(b) Objective Intelligibility & Pun Preservation (95% CI)")
    ax2.legend([b1, b2], ["ASR CER (%) ↓ [left]", "Pun Pinyin Recall (%) ↑ [right]"], frameon=False, loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_accent_x_content.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2(s1_rows: list[dict], out_dir: Path, has_proxy: bool) -> None:
    speakers = ["Uncle_Fu", "Dylan", "Eric"]
    spk_labels = ["Mandarin\n(Uncle_Fu)", "Beijing\n(Dylan)", "Sichuan\n(Eric)"]
    x = np.arange(len(speakers))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    panels = [
        (axes[0], "D" if has_proxy else "f0_std_st", "Delivery Score D (1-5, zoomed)" if has_proxy else "F0 Std (semitones)", "(a) Neutral vs Stand-up Delivery D", (3.6, 4.25) if has_proxy else None),
        (axes[1], "f0_std_st", "F0 Pitch Variation (semitones)", "(b) Objective Prosodic Range (95% CI)", (3.5, 7.6)),
    ]
    for ax, metric, ylabel, title, ylim in panels:
        for idx, (deliv, label, color) in enumerate(
            [("neutral", "Neutral (0.2s pause)", "#94a3b8"), ("standup", "Stand-up (Instruct + 0.8s)", "#2563eb")]
        ):
            means, elo, ehi = [], [], []
            for spk in speakers:
                m, lo, hi, _ = group_ci(s1_rows, lambda r, d=deliv, s=spk: r["delivery"] == d and r["speaker"] == s, metric)
                means.append(m)
                elo.append(max(0.0, m - lo))
                ehi.append(max(0.0, hi - m))
            offset = (-width / 2) if idx == 0 else (width / 2)
            ax.bar(
                x + offset, means, width, yerr=[elo, ehi], capsize=4,
                label=label, color=color, alpha=0.9, edgecolor="#1e293b", linewidth=0.7
            )
        ax.set_xticks(x)
        ax.set_xticklabels(spk_labels)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_delivery_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3(s2_rows: list[dict], s3_rows: list[dict], out_dir: Path, has_proxy: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    metrics = [("T", "Text Humor T", "#64748b"), ("H", "Audio Humor H", "#2563eb"), ("D", "Delivery Help D", "#0d9488")] if has_proxy else [("f0_std_st", "F0 Std (st)", "#2563eb")]

    for ax, rows, arms, labels, title in [
        (axes[0], s2_rows, ("third_person", "first_person"), ("3rd-Person Observer", "1st-Person Personal"), "(a) Personal Story Framing (N=8 pairs x 3 seeds)"),
        (axes[1], s3_rows, ("unprimed", "primed"), ("Unprimed Setup", "Primed Dual-Reading"), "(b) Pun Dual-Reading Priming (N=6 pairs x 3 seeds)"),
    ]:
        x = np.arange(len(metrics))
        width = 0.34
        for idx, (arm, arm_label, alpha) in enumerate(zip(arms, labels, (0.5, 0.95))):
            means, elo, ehi = [], [], []
            for m_key, _, _ in metrics:
                m, lo, hi, _ = group_ci(rows, lambda r, a=arm: r["arm"] == a, m_key)
                means.append(m)
                elo.append(max(0.0, m - lo))
                ehi.append(max(0.0, hi - m))
            offset = (-width / 2) if idx == 0 else (width / 2)
            ax.bar(
                x + offset, means, width, yerr=[elo, ehi], capsize=4,
                label=arm_label, color="#2563eb" if idx == 1 else "#94a3b8",
                alpha=alpha, edgecolor="#1e293b", linewidth=0.7
            )
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in metrics])
        ax.set_ylabel("Score (1-5, zoomed)" if has_proxy else "F0 Std (semitones)")
        if has_proxy:
            ax.set_ylim(3.0, 4.48)
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_framing_and_priming.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig4(s4_rows: list[dict], out_dir: Path, has_proxy: bool) -> None:
    if not s4_rows:
        return
    speakers = ["Uncle_Fu", "Dylan", "Eric"]
    spk_labels = ["Mandarin\n(Uncle_Fu)", "Beijing\n(Dylan)", "Sichuan\n(Eric)"]
    x = np.arange(len(speakers))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)

    # Panel A: Accent Naturalness & Humor H on Real OpenMic 5-Topic Scripts
    ax = axes[0]
    if has_proxy:
        for idx, (m_key, m_label, color) in enumerate(
            [("accent_naturalness", "Accent Naturalness", "#0d9488"), ("H", "Humor Score H", "#2563eb")]
        ):
            means, elo, ehi = [], [], []
            for spk in speakers:
                m, lo, hi, _ = group_ci(s4_rows, lambda r, s=spk: r["speaker"] == s, m_key)
                means.append(m)
                elo.append(max(0.0, m - lo))
                ehi.append(max(0.0, hi - m))
            offset = (-width / 2) if idx == 0 else (width / 2)
            ax.bar(
                x + offset, means, width, yerr=[elo, ehi], capsize=4,
                label=m_label, color=color, alpha=0.88, edgecolor="#1e293b", linewidth=0.7
            )
        ax.set_ylabel("Score (1-5, zoomed)")
        ax.set_ylim(3.2, 4.22)
    else:
        means, elo, ehi = [], [], []
        for spk in speakers:
            m, lo, hi, _ = group_ci(s4_rows, lambda r, s=spk: r["speaker"] == s, "speech_rate_cps")
            means.append(m)
            elo.append(max(0.0, m - lo))
            ehi.append(max(0.0, hi - m))
        ax.bar(x, means, 0.45, yerr=[elo, ehi], capsize=4, label="Speech Rate (cps)", color="#2563eb", alpha=0.88, edgecolor="#1e293b", linewidth=0.7)
        ax.set_ylabel("Speech Rate (chars/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(spk_labels)
    ax.set_title("(a) Real OpenMic Scripts: Naturalness & H (N=10x3)", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Dual-axis ASR CER (%) vs F0 Pitch Variation (st)
    ax2 = axes[1]
    ax2_r = ax2.twinx()
    cer_m, cer_lo, cer_hi = [], [], []
    f0_m, f0_lo, f0_hi = [], [], []
    for spk in speakers:
        m, lo, hi, _ = group_ci(s4_rows, lambda r, s=spk: r["speaker"] == s, "cer_mean")
        cer_m.append(m * 100.0)
        cer_lo.append(max(0.0, (m - lo) * 100.0))
        cer_hi.append(max(0.0, (hi - m) * 100.0))

        fm, flo, fhi, _ = group_ci(s4_rows, lambda r, s=spk: r["speaker"] == s, "f0_std_st")
        f0_m.append(fm)
        f0_lo.append(max(0.0, fm - flo))
        f0_hi.append(max(0.0, fhi - fm))

    b1 = ax2.bar(
        x - width / 2, cer_m, width, yerr=[cer_lo, cer_hi], capsize=4,
        label="ASR CER (%) ↓", color="#ef4444", alpha=0.85, edgecolor="#1e293b", linewidth=0.7
    )
    b2 = ax2_r.bar(
        x + width / 2, f0_m, width, yerr=[f0_lo, f0_hi], capsize=4,
        label="F0 Std (semitones) ↑", color="#2563eb", alpha=0.85, edgecolor="#1e293b", linewidth=0.7
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(spk_labels)
    ax2.set_ylabel("ASR CER (%)", color="#b91c1c")
    ax2_r.set_ylabel("F0 Pitch Variation (semitones)", color="#1d4ed8")
    ax2.set_ylim(0.0, max(7.0, max(cer_m) + 2.2))
    ax2_r.set_ylim(3.0, 8.2)
    ax2.set_title("(b) Real OpenMic Scripts: CER vs F0 Range", fontsize=11)
    ax2.legend([b1, b2], ["ASR CER (%) ↓ [left]", "F0 Std (st) ↑ [right]"], frameon=False, loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_openmic_real_scripts.{ext}", bbox_inches="tight")
    plt.close(fig)


def merge_datasets(obj_csv: Path, proxy_jsonl: Path | None) -> tuple[list[dict], bool]:
    with obj_csv.open(encoding="utf-8", newline="") as fh:
        obj_rows = list(csv.DictReader(fh))
    proxy_map = {}
    if proxy_jsonl and proxy_jsonl.is_file():
        for line in proxy_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "audio":
                proxy_map[rec["clip_id"]] = rec
    has_proxy = len(proxy_map) > 0
    merged = []
    for r in obj_rows:
        out = dict(r)
        for k in ("duration_sec", "rtf", "f0_median_hz", "f0_std_st", "f0_iqr_st", "rms_dynamic_range_db", "speech_rate_cps", "measured_pause_sec", "cer_sense", "cer_para", "cer_mean", "pun_char_recall", "pun_pinyin_recall"):
            if out.get(k) not in (None, ""):
                out[k] = float(out[k])
            else:
                out[k] = None
        if has_proxy and r["clip_id"] in proxy_map:
            pr = proxy_map[r["clip_id"]]
            for k in ("H", "D", "T", "clarity", "pause_fit", "accent_naturalness"):
                out[k] = pr.get(k)
        merged.append(out)
    return merged, has_proxy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", type=Path, help="Path to objective_metrics.csv")
    parser.add_argument("--proxy", type=Path, help="Optional path to proxy_scores.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for figures & tables")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run end-to-end stats & plots on synthetic data")
    parser.add_argument("--stimuli", type=Path, default=Path(__file__).with_name("stimuli.json"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.synthetic_demo:
        stimuli = json.loads(args.stimuli.read_text(encoding="utf-8"))
        rows = make_synthetic_rows(stimuli)
        has_proxy = True
    else:
        if not args.objective:
            raise ValueError("Provide --objective or pass --synthetic-demo")
        rows, has_proxy = merge_datasets(args.objective, args.proxy)

    s1 = [r for r in rows if r["study"] == "study1"]
    s2 = [r for r in rows if r["study"] == "study2"]
    s3 = [r for r in rows if r["study"] == "study3"]
    s4 = [r for r in rows if r["study"] == "study4"]

    comparisons = []
    # Study 1 paired comparisons
    for cat in ("personal_roast", "phonetic_pun"):
        sub = [r for r in s1 if r["category"] == cat]
        metrics_s1 = (
            ["H", "D", "clarity", "pause_fit", "accent_naturalness", "cer_mean", "f0_std_st", "speech_rate_cps"]
            if has_proxy
            else ["cer_mean", "f0_std_st", "speech_rate_cps"]
        )
        for metric in metrics_s1:
            comparisons.append({"group": f"study1:{cat}", **paired_summary(sub, "Uncle_Fu_standup", "Dylan_standup", metric)})
            comparisons.append({"group": f"study1:{cat}", **paired_summary(sub, "Uncle_Fu_standup", "Eric_standup", metric)})
            comparisons.append({"group": f"study1:{cat}", **paired_summary(sub, "Dylan_standup", "Eric_standup", metric)})
        if cat == "phonetic_pun":
            for pk_m in ("pun_char_recall", "pun_pinyin_recall"):
                comparisons.append({"group": f"study1:{cat}", **paired_summary(sub, "Uncle_Fu_standup", "Eric_standup", pk_m)})
                comparisons.append({"group": f"study1:{cat}", **paired_summary(sub, "Dylan_standup", "Eric_standup", pk_m)})
    # Delivery ablation across speakers
    for spk in ("Uncle_Fu", "Dylan", "Eric"):
        deliv_metrics = (
            ["H", "D", "clarity", "pause_fit", "cer_mean", "f0_std_st", "measured_pause_sec", "speech_rate_cps"]
            if has_proxy
            else ["cer_mean", "f0_std_st", "measured_pause_sec", "speech_rate_cps"]
        )
        for metric in deliv_metrics:
            comparisons.append({"group": f"study1_delivery:{spk}", **paired_summary(s1, f"{spk}_neutral", f"{spk}_standup", metric)})

    # Study 2 & 3 paired comparisons
    s23_metrics = (
        ["T", "H", "D", "clarity", "pause_fit", "f0_std_st"]
        if has_proxy
        else ["f0_std_st"]
    )
    for metric in s23_metrics:
        comparisons.append({"group": "study2:framing", **paired_summary(s2, "third_person", "first_person", metric)})
        comparisons.append({"group": "study3:priming", **paired_summary(s3, "unprimed", "primed", metric)})

    if s4:
        s4_metrics = (
            ["H", "D", "clarity", "accent_naturalness", "cer_mean", "f0_std_st", "speech_rate_cps"]
            if has_proxy
            else ["cer_mean", "f0_std_st", "speech_rate_cps"]
        )
        for metric in s4_metrics:
            comparisons.append({"group": "study4:real_openmic", **paired_summary(s4, "Uncle_Fu_standup", "Dylan_standup", metric)})
            comparisons.append({"group": "study4:real_openmic", **paired_summary(s4, "Uncle_Fu_standup", "Eric_standup", metric)})
            comparisons.append({"group": "study4:real_openmic", **paired_summary(s4, "Dylan_standup", "Eric_standup", metric)})

    summary = {
        "synthetic_demo": bool(args.synthetic_demo),
        "n_rows": len(rows),
        "has_proxy_scores": has_proxy,
        "comparisons": comparisons,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# CSW Delivery Study Summary",
        "",
        f"- Mode: {'SYNTHETIC DEMO' if args.synthetic_demo else 'REAL EXPERIMENT'}",
        f"- Rows: {len(rows)} | Proxy scores included: {has_proxy}",
        "",
        "| Group | Comparison (B - A) | Metric | N | Mean A [95% CI] | Mean B [95% CI] | Delta [95% CI] | Exact p |",
        "|---|---|---|---:|---|---|---|---|",
    ]
    for c in comparisons:
        if c["n_items"] == 0:
            continue
        md_lines.append(
            f"| {c['group']} | {c['arm_b']} vs {c['arm_a']} | {c['metric']} | {c['n_items']} | "
            f"{c['mean_a']:.3f} [{c['ci_a'][0]:.3f}, {c['ci_a'][1]:.3f}] | "
            f"{c['mean_b']:.3f} [{c['ci_b'][0]:.3f}, {c['ci_b'][1]:.3f}] | "
            f"{c['delta']:+.3f} [{c['delta_ci'][0]:+.3f}, {c['delta_ci'][1]:+.3f}] | {c['p_value']:.4f} |"
        )
    (args.out / "summary_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    plot_fig1(s1, args.out, has_proxy)
    plot_fig2(s1, args.out, has_proxy)
    plot_fig3(s2, s3, args.out, has_proxy)
    plot_fig4(s4, args.out, has_proxy)
    print(f"Saved summary + figures to {args.out}")


if __name__ == "__main__":
    main()
