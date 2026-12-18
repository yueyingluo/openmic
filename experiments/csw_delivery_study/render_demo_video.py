#!/usr/bin/env python3
"""Render a 1280x720 audiovisual ablation demo video (MP4) for OpenMic CSW TTS."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
import textwrap
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np
import soundfile as sf

FPS = 24
W, H = 1280, 720
SR = 16000

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]


def find_cjk_font() -> FontProperties | None:
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            return FontProperties(fname=p)
    return None


def load_rows(manifest_path: Path, obj_csv: Path, proxy_jsonl: Path) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_id[r["clip_id"]] = r
    with obj_csv.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            cid = r["clip_id"]
            if cid in by_id:
                for k in ("cer_mean", "f0_std_st", "measured_pause_sec", "speech_rate_cps"):
                    by_id[cid][k] = float(r[k]) if r.get(k) not in (None, "") else 0.0
    for line in proxy_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "audio" and r["clip_id"] in by_id:
                for k in ("H", "D", "clarity", "accent_naturalness"):
                    by_id[r["clip_id"]][k] = float(r[k])
    return by_id


def find_pause_window(y: np.ndarray, sr: int = SR) -> tuple[float, float]:
    hop = int(0.01 * sr)
    win = int(0.025 * sr)
    rms = np.array([np.sqrt(np.mean(y[i : i + win] ** 2) + 1e-12) for i in range(0, max(1, len(y) - win), hop)])
    silent = rms < 0.012
    lo = int(0.18 * len(silent))
    hi = int(0.85 * len(silent))
    best_len, best_start, cur_len, cur_start = 0, lo, 0, lo
    for idx in range(lo, hi):
        if silent[idx]:
            if cur_len == 0:
                cur_start = idx
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    return best_start * 0.01, (best_start + best_len) * 0.01


def wrap_cn(text: str, width: int = 34) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False))


def render_title_frame(cjk_font: FontProperties | None) -> np.ndarray:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#0f172a")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0f172a")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.66, "OpenMic · CSW TTS Ablation Demo", ha="center", va="center",
            fontsize=32, fontweight="bold", color="#f8fafc")
    ax.text(0.5, 0.54, "Real OpenMic Script Accent Trade-off & Phonetic Pun Fidelity", ha="center", va="center",
            fontsize=18, color="#93c5fd")
    ax.text(0.5, 0.40, "Qwen3-TTS-12Hz-1.7B-CustomVoice  |  Mandarin (Uncle_Fu) vs Beijing (Dylan) vs Sichuan (Eric)\nControlled -21.5 LUFS Loudness  ·  Deterministic 0.8s Pre-Punchline Pause",
            ha="center", va="center", fontsize=13.5, color="#cbd5e1", linespacing=1.6)
    ax.text(0.5, 0.20, "Part 1: Same Real OpenMic Script (deadline) Across 3 Accents   →   Part 2: Phonetic Pun Contrast (n/l)",
            ha="center", va="center", fontsize=13, color="#38bdf8", fontproperties=cjk_font)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return rgba


def render_clip_frame(
    *,
    cjk_font: FontProperties | None,
    part_title: str,
    accent_label: str,
    accent_color: str,
    setup_cn: str,
    punch_cn: str,
    gloss_en: str,
    footnote: str,
    y: np.ndarray,
    t_cur: float,
    dur: float,
    pause_span: tuple[float, float],
    metrics: dict,
) -> np.ndarray:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#f8fafc")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#f8fafc")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header bar
    ax.add_patch(FancyBboxPatch((0.03, 0.88), 0.94, 0.085, boxstyle="round,pad=0.008,rounding_size=0.012",
                                facecolor="#0f172a", edgecolor="none"))
    ax.text(0.05, 0.922, part_title, va="center", ha="left", fontsize=15, fontweight="bold", color="#f8fafc")
    ax.add_patch(FancyBboxPatch((0.72, 0.895), 0.23, 0.055, boxstyle="round,pad=0.005,rounding_size=0.01",
                                facecolor=accent_color, edgecolor="none"))
    ax.text(0.835, 0.922, accent_label, va="center", ha="center", fontsize=13.5, fontweight="bold", color="#ffffff")

    # Script card
    ax.add_patch(FancyBboxPatch((0.03, 0.45), 0.94, 0.40, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2))

    p0, p1 = pause_span
    in_setup = t_cur < p0
    in_pause = p0 <= t_cur <= p1
    in_punch = t_cur > p1

    setup_col = "#1e3a8a" if in_setup else "#64748b"
    pause_bg = "#fef3c7" if in_pause else "#f1f5f9"
    pause_fg = "#b45309" if in_pause else "#475569"
    punch_col = "#b91c1c" if in_punch else "#64748b"

    ax.text(0.055, 0.81, "[SETUP]", va="top", ha="left", fontsize=11.5, fontweight="bold", color=setup_col)
    ax.text(0.145, 0.81, wrap_cn(setup_cn, 36), va="top", ha="left", fontsize=16,
            color=setup_col, fontweight="bold" if in_setup else "normal", fontproperties=cjk_font)

    ax.add_patch(FancyBboxPatch((0.055, 0.655), 0.21, 0.042, boxstyle="round,pad=0.004,rounding_size=0.008",
                                facecolor=pause_bg, edgecolor=pause_fg, linewidth=1.0 if in_pause else 0.6))
    ax.text(0.16, 0.676, "PAUSE  0.80 s", va="center", ha="center", fontsize=11, fontweight="bold", color=pause_fg)

    ax.text(0.055, 0.62, "[PUNCHLINE]", va="top", ha="left", fontsize=11.5, fontweight="bold", color=punch_col)
    ax.text(0.175, 0.62, wrap_cn(punch_cn, 35), va="top", ha="left", fontsize=16,
            color=punch_col, fontweight="bold" if in_punch else "normal", fontproperties=cjk_font)

    ax.text(0.055, 0.475, f"EN Gloss: {gloss_en}", va="bottom", ha="left", fontsize=11.5, color="#475569", style="italic")

    # Bottom-left: Waveform + playhead
    ax.add_patch(FancyBboxPatch((0.03, 0.06), 0.56, 0.36, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2))
    ax_wav = fig.add_axes([0.06, 0.11, 0.50, 0.25], facecolor="#f8fafc")
    ds = max(1, len(y) // 800)
    t_axis = np.linspace(0, dur, len(y[::ds]))
    ax_wav.fill_between(t_axis, -np.abs(y[::ds]), np.abs(y[::ds]), color=accent_color, alpha=0.45)
    ax_wav.axvspan(p0, p1, color="#f59e0b", alpha=0.22, label="0.8s Pause")
    ax_wav.axvline(t_cur, color="#dc2626", linewidth=2.2)
    ax_wav.set_xlim(0, dur)
    ax_wav.set_ylim(-0.95, 0.95)
    ax_wav.set_yticks([])
    ax_wav.set_xlabel(f"Playback Time: {t_cur:.1f}s / {dur:.1f}s  (-21.5 LUFS)", fontsize=10, color="#334155")
    ax_wav.set_title("16 kHz Waveform & Deterministic Pause Window", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax_wav.spines["top"].set_visible(False)
    ax_wav.spines["right"].set_visible(False)

    # Bottom-right: Real Measured Metrics
    ax.add_patch(FancyBboxPatch((0.61, 0.06), 0.36, 0.36, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2))
    ax.text(0.63, 0.385, "Measured Clip Metrics", va="center", ha="left", fontsize=13.5, fontweight="bold", color="#0f172a")

    bars = [
        ("ASR CER (%)", f"{metrics['cer_mean']*100:.2f}%", min(metrics["cer_mean"] * 100.0 / 8.0, 1.0), "#ef4444", 0.31),
        ("F0 Range (st)", f"{metrics['f0_std_st']:.2f} st", min(metrics["f0_std_st"] / 9.0, 1.0), "#2563eb", 0.235),
        ("Naturalness", f"{metrics['accent_naturalness']:.2f} / 5", min(metrics["accent_naturalness"] / 5.0, 1.0), "#059669", 0.16),
    ]
    for label, val_str, frac, col, y_pos in bars:
        ax.text(0.63, y_pos + 0.025, label, va="center", ha="left", fontsize=10.5, color="#334155", fontweight="bold")
        ax.text(0.95, y_pos + 0.025, val_str, va="center", ha="right", fontsize=10.5, color="#0f172a", fontweight="bold")
        ax.add_patch(FancyBboxPatch((0.63, y_pos - 0.012), 0.32, 0.022, boxstyle="round,pad=0.001,rounding_size=0.006",
                                    facecolor="#e2e8f0", edgecolor="none"))
        ax.add_patch(FancyBboxPatch((0.63, y_pos - 0.012), max(0.01, 0.32 * frac), 0.022, boxstyle="round,pad=0.001,rounding_size=0.006",
                                    facecolor=col, edgecolor="none"))

    ax.text(0.63, 0.088, footnote, va="center", ha="left", fontsize=9.8, color="#475569", fontproperties=cjk_font)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return rgba


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--objective", type=Path, required=True)
    parser.add_argument("--proxy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path)
    args = parser.parse_args()

    rows = load_rows(args.manifest, args.objective, args.proxy)
    wav_root = args.manifest.parent
    cjk_font = find_cjk_font()

    specs = [
        {
            "clip_id": "s4__s4_deadline_02__Uncle_Fu_standup__seed101",
            "part_title": "Part 1: Real OpenMic Script (deadline) — Same Script, 3 Accents",
            "accent_label": "Mandarin · Uncle_Fu",
            "accent_color": "#475569",
            "gloss_en": "I wrote a semester plan on Page 1; by Week 7, that page was whiter than my future.",
            "footnote": "Study 4 (N=10 real OpenMic excerpts): Mandarin baseline",
            "snapshot": "frame_part1_mandarin.png",
        },
        {
            "clip_id": "s4__s4_deadline_02__Dylan_standup__seed101",
            "part_title": "Part 1: Real OpenMic Script (deadline) — Same Script, 3 Accents",
            "accent_label": "Beijing · Dylan",
            "accent_color": "#2563eb",
            "gloss_en": "I wrote a semester plan on Page 1; by Week 7, that page was whiter than my future.",
            "footnote": "Study 4 Pareto optimum: lowest CER + highest F0 pitch range",
            "snapshot": "frame_part1.png",
        },
        {
            "clip_id": "s4__s4_deadline_02__Eric_standup__seed101",
            "part_title": "Part 1: Real OpenMic Script (deadline) — Same Script, 3 Accents",
            "accent_label": "Sichuan · Eric",
            "accent_color": "#d97706",
            "gloss_en": "I wrote a semester plan on Page 1; by Week 7, that page was whiter than my future.",
            "footnote": "Study 4: highest accent naturalness, faster rate, higher CER",
            "snapshot": None,
        },
        {
            "clip_id": "s1__s1_pun_01__Dylan_standup__seed101",
            "part_title": "Part 2: Phonetic Pun Contrast (n / l) — Clarity vs Dialect Trade-off",
            "accent_label": "Beijing · Dylan",
            "accent_color": "#2563eb",
            "gloss_en": "Handed him an iced blue drink ('lanshou') -> heart feels even worse ('nanshou').",
            "footnote": "Study 1 Phonetic Puns: Beijing Pun Pinyin Recall = 100.0%",
            "snapshot": None,
        },
        {
            "clip_id": "s1__s1_pun_01__Eric_standup__seed101",
            "part_title": "Part 2: Phonetic Pun Contrast (n / l) — Clarity vs Dialect Trade-off",
            "accent_label": "Sichuan · Eric",
            "accent_color": "#d97706",
            "gloss_en": "Handed him an iced blue drink ('lanshou') -> heart feels even worse ('nanshou').",
            "footnote": "Study 1 Phonetic Puns: Sichuan Pun Pinyin Recall drops to 91.7%",
            "snapshot": "frame_part2.png",
        },
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.frames_dir:
        args.frames_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        audio_segments = []
        gap_between = np.zeros(int(0.35 * SR), dtype=np.float32)

        # Title card (2.0s silent)
        title_sec = 2.0
        audio_segments.append(np.zeros(int(title_sec * SR), dtype=np.float32))

        clip_data = []
        for s in specs:
            row = rows[s["clip_id"]]
            y, sr = sf.read(str(wav_root / row["wav_path"]), dtype="float32")
            if y.ndim > 1:
                y = y[:, 0]
            assert sr == SR
            dur = len(y) / SR
            pause_span = find_pause_window(y, SR)
            audio_segments.append(y)
            audio_segments.append(gap_between)
            clip_data.append((s, row, y, dur, pause_span))

        combined_wav = tmp / "combined.wav"
        sf.write(str(combined_wav), np.concatenate(audio_segments), SR, subtype="PCM_16")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(combined_wav),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(args.out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        # Write 2.0s title frames
        title_frame = render_title_frame(cjk_font)
        title_bytes = title_frame.tobytes()
        for _ in range(int(round(title_sec * FPS))):
            proc.stdin.write(title_bytes)

        gap_frames = int(round(0.35 * FPS))
        for s, row, y, dur, pause_span in clip_data:
            n_frames = int(round(dur * FPS))
            mid_idx = int(0.68 * n_frames)
            last_frame_bytes = b""
            for fi in range(n_frames):
                t_cur = min(dur, fi / FPS)
                rgba = render_clip_frame(
                    cjk_font=cjk_font,
                    part_title=s["part_title"],
                    accent_label=s["accent_label"],
                    accent_color=s["accent_color"],
                    setup_cn=row["setup"],
                    punch_cn=row["punchline"],
                    gloss_en=s["gloss_en"],
                    footnote=s["footnote"],
                    y=y,
                    t_cur=t_cur,
                    dur=dur,
                    pause_span=pause_span,
                    metrics=row,
                )
                if args.frames_dir and s["snapshot"] and fi == mid_idx:
                    plt.imsave(str(args.frames_dir / s["snapshot"]), rgba)
                last_frame_bytes = rgba.tobytes()
                proc.stdin.write(last_frame_bytes)
            for _ in range(gap_frames):
                proc.stdin.write(last_frame_bytes)

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}")

    print(f"Rendered demo video -> {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
