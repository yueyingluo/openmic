"""Listen to a new independent training run without changing the team model."""

import argparse
import json
import time
from pathlib import Path

from openmic.dylan import plan, save
from openmic.dylan_audio import Engine
from openmic.tts import TTSResult
from prepare import ROOT, require, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Fresh train.py output directory")
    parser.add_argument("--checks", type=Path, default=ROOT / "artifacts/dylan/checks")
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.root / "out/dylan/result.json").read_bytes())
    require(
        result["arm"] == "dylan"
        and result["selected"] == min(result["epochs"], key=lambda e: e["dev"])["epoch"],
        "dev",
    )
    model = args.root / "models/dylan"
    meta = json.loads((model / "manifest9.json").read_bytes())
    require(
        meta["arm"] == "dylan" and meta["assembled"] == sha(model / "model.safetensors"),
        "new checkpoint",
    )
    schedule = plan(args.script.read_text(encoding="utf-8-sig"))
    engine = Engine(model, args.checks, meta["assembled"])
    tic = time.monotonic()
    audio, report, subs = engine.perform(schedule)
    report.update(generation_seconds=time.monotonic() - tic, selected_epoch=result["selected"])
    meta = TTSResult(
        audio=audio,
        media_type="audio/wav",
        model="Qwen3-TTS-1.7B retrained",
        voice="Dylan",
        sample_rate=16000,
        channels=1,
        duration_seconds=report["seconds"],
        generation_seconds=report["generation_seconds"],
    )
    save(args.wav, (meta, report, subs))


if __name__ == "__main__":
    main()
