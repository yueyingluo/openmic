"""OpenMic live delivery. Planning works without Torch, a GPU or network access."""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

from openmic.humor_generation import clean_writer_script
from openmic.tts import TTSResult
from openmic.tts_integrity_plan import build_integrity_plan
from openmic.tts_review import normalized_spoken_text
from openmic.tts_stage_plan import build_plan

MODEL_SHA = "4326201a94701f974b269de704620718b3dffadb74b6ca17a27ec1f294d2a0c8"
STYLE = "用普通话，像和朋友聊天一样讲这个小故事，轻松自然，语气有一点幽默。"
EMOTIONS = {
    "neutral": "",
    "happy": "带着笑意。",
    "sad": "有点委屈。",
    "angry": "有一点生气。",
    "surprised": "带一点意外。",
    "calm": "一本正经地说。",
    "serious": "语气认真。",
    "self_deprecating": "像拿自己开涮。",
}
_LOCK = threading.Lock()


def script_from_result(result, mock=False):
    """Choose the final approved pair of messages, keeping the coach's controls."""
    if not result.approved or result.validation_issues:
        raise ValueError("请先通过 QualityController 和本地脚本检查")
    messages = {m.agent: m.content for m in result.messages}
    writer = messages.get("JokeWriter", "")
    coach = messages.get("PerformanceCoach", "")
    if mock:
        # Mock returns prose directions instead of a second copy of the script.
        return writer.strip()
    body = re.findall(r"<SCRIPT>\s*(.*?)\s*</SCRIPT>", coach, re.I | re.S)
    if not writer or len(body) != 1 or not body[0]:
        raise ValueError("需要最新的 JokeWriter 稿和一份完整的 PerformanceCoach <SCRIPT>")
    if _words(clean_writer_script(writer)) != _words(body[0]):
        raise ValueError("PerformanceCoach 与 JokeWriter 的台词不一致，请复核")
    return body[0]


def _words(body):
    # Protect opening lines before the first [SETUP] from legacy preamble cleanup.
    return normalized_spoken_text("<SCRIPT>" + body + "</SCRIPT>")


def _spans(text):
    spans = []
    pos = 0
    for part in re.split(r"(<strong>.*?</strong>)", text, flags=re.S):
        if part.startswith("<strong>"):
            part = part[8:-9]
            spans.append((pos, pos + len(part)))
        pos += len(part)
    return spans


def plan(script):
    if re.search(r"</?SCRIPT>", script, re.I):
        blocks = re.findall(r"<SCRIPT>\s*(.*?)\s*</SCRIPT>", script, re.I | re.S)
        if len(blocks) != 1:
            raise ValueError("只接受一份完整的 <SCRIPT>")
        body = blocks[0]
    else:
        body = script.strip()
    script = "<SCRIPT>" + body + "</SCRIPT>"
    stage = build_plan(script)
    integrity = build_integrity_plan(script, stage)
    speech, pauses, pending = [], {}, None
    for event in stage["source_events"]:
        if event["kind"] == "pause":
            pending = max(pending or 0, event["seconds"])
        else:
            pauses[len(speech)] = pending
            speech.append(event)
            pending = None
    jobs = []
    for i, unit in enumerate(integrity["units"]):
        k, a, b = unit["source_index"], unit["start"], unit["end"]
        event = speech[k]
        spans = [
            [max(a, x) - a, min(b, y) - a]
            for x, y in _spans(event["text"])
            if max(a, x) < min(b, y)
        ]
        text = unit["text"]
        gap = pauses[k] if a == 0 else None
        # Exactly the internal 2 s transitions change. Protect entrance and ending.
        if gap is None:
            gap = 0.42 if i else 0.23
        elif i and gap == 2:
            gap = 1.10
        jobs.append(
            dict(
                key=f"s{i:02d}",
                speaker="dylan",
                text=text,
                role=event["role"],
                beat=event["beat"],
                emotion=event["emotion"],
                requested_speed=event["speed"],
                instruct=STYLE + EMOTIONS[event["emotion"]],
                spans=spans,
                emphasis=[text[x:y] for x, y in spans],
                before=unit["source_pause_before_seconds"],
                gap=gap,
            )
        )
    if _words("".join(q["text"] for q in jobs)) != _words(body):
        raise ValueError("分句与原稿正文不一致，请检查表演标记")
    return dict(
        script_sha256=stage["source_script_sha256"],
        jobs=jobs,
        tail=2.0 if pending is None else pending,
    )


def check_model(root):
    model = Path(root) / "models/dylan"
    path = model / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"请先按 docs/DYLAN.md 还原模型，缺少 {path}")
    meta = json.loads((model / "manifest9.json").read_bytes())
    if meta.get("arm") != "dylan" or meta.get("assembled") != MODEL_SHA:
        raise ValueError("需要交付版 Dylan 权重")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA:
        raise ValueError("交付版 Dylan 模型校验失败")
    return model


@lru_cache(maxsize=1)
def _engine(root):
    model = check_model(root)
    from openmic.dylan_audio import Engine

    return Engine(model, root / "checks")


def synthesize(script, root=None, source_id=None, offset=0):
    """One shared entry for Streamlit and CLI. Serialize GPU use and RNG changes."""
    schedule = plan(script)
    path = Path(root or os.getenv("OPENMIC_DYLAN_ROOT", "artifacts/dylan")).resolve()
    start = time.monotonic()
    with _LOCK:
        audio, report, subs = _engine(path).perform(schedule, offset)
    elapsed = time.monotonic() - start
    report.update(generation_seconds=elapsed, adaptation_source_id=source_id)
    meta = TTSResult(
        audio=audio,
        media_type="audio/wav",
        model="Qwen3-TTS-1.7B OpenMic SFT",
        voice="Dylan",
        sample_rate=16000,
        channels=1,
        duration_seconds=report["seconds"],
        generation_seconds=elapsed,
    )
    return meta, report, subs


def save(wav, result):
    meta, report, subs = result
    if wav.suffix.lower() != ".wav":
        raise ValueError("请使用 .wav 后缀")
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.write_bytes(meta.audio)
    wav.with_suffix(".srt").write_bytes(subs.encode("utf8"))
    wav.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(wav, "Dylan", meta.duration_seconds, "s", "待核听", report["review"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True, type=Path)
    parser.add_argument("--root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--wav", type=Path)
    args = parser.parse_args()
    script = args.script.read_text(encoding="utf-8-sig")
    if args.plan:
        print(json.dumps(plan(script), ensure_ascii=False, indent=2))
    else:
        save(args.wav, synthesize(script, args.root))


if __name__ == "__main__":
    main()
