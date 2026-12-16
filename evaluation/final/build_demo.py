"""Build an offline deck from the approved classroom excerpt, using only the stdlib."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import wave


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = REPO / "assets/jyb_midterm_audio/deadline_02_first_performance.wav"
DIGEST = "4153d18b6b12ff7de3504924b3e46b2f274b33786d337e60626c842978125487"


def make_clips():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Classroom excerpt has changed. Recheck pause locations.")
    with wave.open(io.BytesIO(raw)) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono 16-bit 16 kHz PCM")
        pcm = f.readframes(f.getnframes())

    # Match only complete 16-bit samples. Silence must exceed 100 ms.
    pattern = re.compile(rb"(?:(?:\x00\x00){1601,})|..", re.DOTALL)
    gaps = [(m.start(), m.end()) for m in pattern.finditer(pcm) if len(m[0]) > 2]
    if len(gaps) != 8:
        raise ValueError("Expected eight silent intervals")
    edits = {
        "source": {},
        "A": {6: 3200},
        "B": {6: 12800},
        "C": {6: 3200, 1: (gaps[1][1] - gaps[1][0]) // 2 + 9600},
        "edit": dict(enumerate([7200, 7200, 4800, 6400, 3200, 8000])),
    }
    clips = {}
    for name, replacements in edits.items():
        updated = pcm
        for k in sorted(replacements, reverse=True):
            start, end = gaps[k]
            updated = updated[:start] + bytes(2 * replacements[k]) + updated[end:]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            w.writeframes(updated)
        clips[name] = base64.b64encode(buf.getvalue()).decode("ascii")
        print(f"{name:6} {len(updated) / 32000:.2f} s")
    return clips


def main():
    clips = make_clips()
    template = (HERE / "slides.template").read_text(encoding="utf-8")
    if set(re.findall('data-id="([^"]+)"', template)) != clips.keys():
        raise ValueError("Playback controls do not match audio clips")
    output = REPO / "artifacts/final-evaluation/OpenMic.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__CLIPS__", json.dumps(clips)), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
