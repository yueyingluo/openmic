#!/usr/bin/env python3
"""Extract verbatim [SETUP]+[PUNCHLINE] pairs from examples/jyb_run_02 into stimuli.json (study4)."""

from __future__ import annotations

import json
import re
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
JYB_DIR = REPO_ROOT / "examples" / "jyb_run_02"
STIMULI_PATH = EXP_DIR / "stimuli.json"

# Choose 2 clean, pure-Chinese setup+punchline pairs per official 5-topic script
SELECTIONS = {
    "shopping": ("网购经历", [0, 1]),
    "canteen": ("食堂选择", [0, 1]),
    "deadline": ("期末赶作业", [0, 2]),
    "fitness": ("健身那些事", [0, 1]),
    "groupwork": ("小组作业", [0, 1]),
}

INSTRUCT_MAP = {
    "shopping": "请用接地气的大学生吐槽口吻说，带着精打细算后的自嘲与反差。",
    "canteen": "请用生动幽默的脱口秀吐槽口吻说，体现面对选择时的纠结与反转。",
    "deadline": "请用大学生熬夜赶作业的轻松自嘲语气说，节奏明快、包袱清晰。",
    "fitness": "请用先满怀斗志、后自我调侃的脱口秀口吻说。",
    "groupwork": "请用带着打工人与小组合作调侃意味的脱口秀口吻说，反差自然。",
}


def strip_tags(line: str) -> str:
    return re.sub(r"\[/?[A-Z_]+(?:=[^\]]+)?\]", "", line).strip()


def extract_pairs(path: Path) -> list[tuple[str, str]]:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(lines) - 1:
        if lines[i].startswith("[SETUP]"):
            setup = strip_tags(lines[i])
            j = i + 1
            while j < len(lines) and lines[j].startswith("[PAUSE"):
                j += 1
            if j < len(lines) and (lines[j].startswith("[PUNCHLINE]") or lines[j].startswith("[CALLBACK]")):
                punch = strip_tags(lines[j])
                pairs.append((setup, punch))
                i = j + 1
                continue
        i += 1
    return pairs


def main() -> None:
    manifest = json.loads((JYB_DIR / "manifest.json").read_text(encoding="utf-8"))
    stimuli = json.loads(STIMULI_PATH.read_text(encoding="utf-8"))

    study4_items = []
    for script_name, (topic_zh, indices) in SELECTIONS.items():
        meta = manifest["scripts"][script_name]
        script_path = REPO_ROOT / meta["path"]
        pairs = extract_pairs(script_path)
        for rank_idx, pair_idx in enumerate(indices, 1):
            setup, punch = pairs[pair_idx]
            study4_items.append(
                {
                    "item_id": f"s4_{script_name}_{rank_idx:02d}",
                    "topic": f"{topic_zh}#{rank_idx}",
                    "script_topic": script_name,
                    "category": "real_openmic",
                    "source_path": meta["path"],
                    "source_sha256": meta["sha256"],
                    "source_pair_index": pair_idx,
                    "setup": setup,
                    "punchline": punch,
                    "standup_instruct": INSTRUCT_MAP[script_name],
                }
            )

    stimuli["study4_real_openmic"] = study4_items
    STIMULI_PATH.write_text(json.dumps(stimuli, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {STIMULI_PATH} with {len(study4_items)} study4_real_openmic items.")


if __name__ == "__main__":
    main()
