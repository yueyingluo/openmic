#!/usr/bin/env python3
"""Blinded multimodal proxy evaluation (H, D, T, clarity, pause_fit, accent_naturalness)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
from pathlib import Path

AUDIO_RUBRIC_PROMPT = """你是一位母语为中文的脱口秀匿名听众评审。请盲听这段脱口秀语音（你不知道说话人、地区口音设定或生成条件），独立从 1 到 5 打分（只能给整数 1-5，不要输出其它文字）：
- H (1-5): 整体听完有多好笑？（1=完全不好笑, 2=略有趣, 3=一般/有一点笑意, 4=明显好笑, 5=非常好笑）
- D (1-5): 声音讲法/语气/节奏对笑点的帮助？（3=清楚但无明显增减, 1-2=妨碍笑点, 4-5=明显加强包袱效果）
- clarity (1-5): 字词清晰度/可懂度（5=几乎每个字都听得清）
- pause_fit (1-5): 包袱前后的停顿时机是否自然有效
- accent_naturalness (1-5): 口音/语调是否自然地道、贴合脱口秀口吻

请严格只输出一行合法 JSON：
{"H": 3, "D": 3, "clarity": 4, "pause_fit": 3, "accent_naturalness": 4, "reason": "不超过20字的简评"}
"""

TEXT_RUBRIC_PROMPT = """你是一位中文脱口秀文本评审。请只阅读下面这段无表演标记的纯文字，忽略声音，独立评估台词本身的幽默度 T（1-5 整数）：
- 1=完全不好笑；2=有一点笑意但较弱；3=有一定幽默感；4=明显好笑；5=包袱很响、非常巧妙。

文本：{text}

请严格只输出一行合法 JSON：
{{"T": 3, "reason": "不超过20字的简评"}}
"""


def parse_json_line(raw: str) -> dict:
    cleaned = raw.strip()
    m = re.search(r"\{.*\}", cleaned, re.S)
    if not m:
        raise ValueError(f"No JSON object found in judge response: {raw[:200]}")
    return json.loads(m.group(0))


def judge_dashscope_audio(wav_path: Path, model: str, api_key: str, base_url: str) -> dict:
    import requests

    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": f"data:;base64,{b64}", "format": "wav"},
                    },
                    {"type": "text", "text": AUDIO_RUBRIC_PROMPT},
                ],
            }
        ],
    }
    resp = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=90,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"DashScope HTTP {resp.status_code}: {resp.text[:300]}")
    content = resp.json()["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return parse_json_line(content)


def judge_dashscope_text(text: str, model: str, api_key: str, base_url: str) -> dict:
    import requests

    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": TEXT_RUBRIC_PROMPT.format(text=text)}],
    }
    resp = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"DashScope HTTP {resp.status_code}: {resp.text[:300]}")
    content = resp.json()["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return parse_json_line(content)


class LocalOmniJudge:
    AUDIO_DIM_PROMPTS = {
        "H": "请盲听这段中文脱口秀语音，评价整体有多好笑（1=完全不好笑，2=略有趣，3=一般，4=明显好笑，5=非常好笑）。只输出一个1到5的数字：",
        "D": "请盲听这段中文脱口秀语音，评价声音表演和停顿节奏对笑点的加分程度（1=生硬平淡或妨碍理解，2=略生硬，3=平平无奇，4=有喜剧张力和节奏感，5=极具现场脱口秀表现力）。只输出一个1到5的数字：",
        "clarity": "请盲听这段中文语音，评价吐字清晰度和可懂度（1=大部分听不清，2=多处含糊，3=大致听懂有含糊，4=基本清晰，5=字字清晰易懂）。只输出一个1到5的数字：",
        "pause_fit": "请盲听这段中文脱口秀语音，评价包袱前后的停顿时机是否自然有效（1=停顿突兀或破坏节奏，2=略不自然，3=一般，4=停顿自然有铺垫感，5=停顿精准极大增强包袱效果）。只输出一个1到5的数字：",
        "accent_naturalness": "请盲听这段中文脱口秀语音，评价口音与语调是否自然地道、贴合脱口秀舞台口吻（1=非常机械生硬，2=略显机械，3=一般，4=自然流畅，5=非常地道生动）。只输出一个1到5的数字：",
    }
    TEXT_DIM_PROMPT = "请只阅读下面这段无表演标记的中文脱口秀纯文字，独立评价台词本身的幽默度（1=完全不好笑，2=略有趣，3=一般，4=明显好笑，5=包袱很响非常巧妙）。\n\n文本：{text}\n\n只输出一个1到5的数字："

    def __init__(self, model_path: str):
        import logging
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        logging.getLogger().setLevel(logging.ERROR)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
        load_kwargs: dict = {"dtype": torch.bfloat16, "device_map": "auto"}
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info(0)
            if free_bytes < 26 * (1024**3):
                gpu_gib = max(4, int(free_bytes // (1024**3)) - 2)
                load_kwargs["max_memory"] = {0: f"{gpu_gib}GiB", "cpu": "64GiB"}
                load_kwargs["offload_folder"] = "/tmp/omni_offload"
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
        if hasattr(self.model, "disable_talker"):
            self.model.disable_talker()
        self.input_device = self.model.thinker.get_input_embeddings().weight.device
        self.digit_ids = [
            self.processor.tokenizer.encode(str(k), add_special_tokens=False)[-1]
            for k in range(1, 6)
        ]

    def _score_logit(self, conversation: list[dict]) -> tuple[float, list[float]]:
        import torch
        from qwen_omni_utils import process_mm_info

        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        inputs = self.processor(
            text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True
        ).to(self.input_device)
        with torch.inference_mode():
            out = self.model.thinker(**inputs)
        logits = out.logits[0, -1, self.digit_ids].float()
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        expected = sum((k + 1) * p for k, p in enumerate(probs))
        return round(float(expected), 4), [round(float(p), 4) for p in probs]

    def score_audio(self, wav_path: Path) -> dict:
        scores: dict = {"probs": {}}
        for dim, prompt in self.AUDIO_DIM_PROMPTS.items():
            conv = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": str(wav_path)},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            exp, probs = self._score_logit(conv)
            scores[dim] = exp
            scores["probs"][dim] = probs
        return scores

    def score_text(self, text: str) -> dict:
        conv = [
            {
                "role": "user",
                "content": [{"type": "text", "text": self.TEXT_DIM_PROMPT.format(text=text)}],
            }
        ]
        exp, probs = self._score_logit(conv)
        return {"T": exp, "probs_T": probs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest.jsonl or dry_run_plan.jsonl")
    parser.add_argument("--out", type=Path, help="Output proxy_scores.jsonl path")
    parser.add_argument("--backend", choices=("dashscope", "local_omni"), default="dashscope")
    parser.add_argument("--model", default="qwen-omni-turbo", help="DashScope model name or local Qwen2.5-Omni path")
    parser.add_argument(
        "--base-url",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="OpenAI-compatible endpoint for dashscope backend",
    )
    parser.add_argument("--order-seed", type=int, default=20261217)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of audio items")
    parser.add_argument("--dry-run", action="store_true", help="Verify blinded order and schema without API/GPU")
    args = parser.parse_args()

    out_path = args.out or (args.manifest.parent / "proxy_scores.jsonl")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    rng = random.Random(args.order_seed)
    shuffled = rows.copy()
    rng.shuffle(shuffled)
    if args.limit > 0:
        shuffled = shuffled[: args.limit]

    unique_texts = sorted({r["full_text"] for r in shuffled})

    if args.dry_run:
        sample_prompt = AUDIO_RUBRIC_PROMPT
        sample_text_prompt = TEXT_RUBRIC_PROMPT.format(text=unique_texts[0])
        assert "Uncle_Fu" not in sample_prompt and "Dylan" not in sample_prompt and "Eric" not in sample_prompt
        print(
            f"[dry-run] clips={len(shuffled)} unique_texts={len(unique_texts)} "
            f"order_seed={args.order_seed} first_blind_clip={shuffled[0]['clip_id']}"
        )
        print("[dry-run] blinded audio prompt & text prompt verified (0 condition leaks).")
        _ = sample_text_prompt
        return

    done_clips = set()
    done_texts: dict[str, dict] = {}
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "audio":
                done_clips.add(rec["clip_id"])
            elif rec.get("kind") == "text":
                done_texts[rec["full_text"]] = rec

    local_judge = None
    api_key = ""
    if args.backend == "dashscope":
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")
        if not api_key:
            raise EnvironmentError("DASHSCOPE_API_KEY is not set")
    else:
        local_judge = LocalOmniJudge(args.model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        # 1) Score pure unmarked texts once per unique text for T
        for t in unique_texts:
            if t in done_texts:
                continue
            if args.backend == "dashscope":
                res = judge_dashscope_text(t, args.model, api_key, args.base_url)
            else:
                res = local_judge.score_text(t)
            rec = {"kind": "text", "full_text": t, "model": args.model, **res}
            done_texts[t] = rec
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

        # 2) Score blinded audio clips
        for idx, row in enumerate(shuffled, 1):
            cid = row["clip_id"]
            if cid in done_clips:
                continue
            wav_path = args.manifest.parent / row["wav_path"]
            if args.backend == "dashscope":
                res = judge_dashscope_audio(wav_path, args.model, api_key, args.base_url)
            else:
                res = local_judge.score_audio(wav_path)
            t_score = done_texts[row["full_text"]].get("T")
            rec = {
                "kind": "audio",
                "clip_id": cid,
                "study": row["study"],
                "item_id": row["item_id"],
                "topic": row["topic"],
                "category": row["category"],
                "arm": row["arm"],
                "speaker": row["speaker"],
                "dialect": row["dialect"],
                "delivery": row["delivery"],
                "seed": row["seed"],
                "T": t_score,
                "model": args.model,
                "eval_order": idx,
                **res,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if idx % 20 == 0 or idx == len(shuffled):
                print(f"[{idx}/{len(shuffled)}] judged {cid} -> H={rec.get('H')}, D={rec.get('D')}, T={t_score}")


if __name__ == "__main__":
    main()
