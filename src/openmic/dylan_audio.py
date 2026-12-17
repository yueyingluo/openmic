"""Dylan production renderer. Also supports offline replay from frozen takes."""

import hashlib
import io
import re
import subprocess

import imageio_ffmpeg
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from pypinyin import Style, lazy_pinyin
from scipy.signal import resample_poly

from openmic.dylan import MODEL_SHA
from openmic.tts_integrity_audio import inspect_edges
from openmic.tts_integrity_gate import _distance as dist, assess_content, normalize_content

R = 16000
ALIGNERS = ("zh-aishell3-pinyin", "zh-large-pinyin")


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def pcm_bytes(x, fmt="WAV"):
    buf = io.BytesIO()
    sf.write(buf, x, R, format=fmt, subtype="PCM_16")
    return buf.getvalue()


def fold(s):
    return "".join(re.findall("[一-龥]", s)).translate(str.maketrans("她它地得", "他他的的"))


def sy(t):
    return lazy_pinyin(fold(t), style=Style.TONE3, neutral_tone_with_five=True)


def align_script(aligners, y, text):
    # Keep the script offsets across punctuation and English words.
    indices = [i for i, c in enumerate(text) if re.fullmatch("[一-龥]", c)]
    verify(indices, f"请在句子里保留中文正文 {text}")
    tables = []
    for aligner in aligners:
        stream = aligner.create_stream()
        stream.accept_waveform(R, y.astype("float32") / 32768)
        result = aligner.compute(stream, text)
        items = [w for w in result.tiers[1].intervals if re.fullmatch("[一-龥]", w.text)]
        verify(
            "".join(z.text for z in items) == "".join(text[i] for i in indices), f"对齐缺字 {text}"
        )
        verify(all(0 <= z.start < z.end <= len(y) / R + 0.015 for z in items), "对齐时间越界")
        tables.append(items)

    def times(w):
        if re.search("[A-Za-z]", text):
            return w.start, w.end
        return round(w.start, 5), round(w.end, 5)

    words = []
    for i, u, v in zip(indices, *tables):
        a, b = times(u)
        c, d = times(v)
        words.append(
            dict(
                index=i,
                char=text[i],
                start=(a + c) / 2,
                end=(b + d) / 2,
                uncertainty=max(abs(a - c), abs(b - d)),
            )
        )
    return words


def tempo(x, rate):
    if rate == 1:
        return x
    fmt = ["-ar", str(R), "-ac", "1", "-f", "s16le"]
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        *fmt,
        "-i",
        "pipe:0",
        "-af",
        f"atempo={rate}",
        *fmt,
        "pipe:1",
    ]
    raw = subprocess.run(
        cmd,
        check=True,
        input=x.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return np.frombuffer(raw.stdout, dtype="<i2").copy()


def stress(words, text, spans, x):
    mask = np.zeros(len(x))
    t = np.arange(len(x)) / R
    records = []
    for a, b in spans:
        matches = [w for w in words if a <= w["index"] < b]
        if not matches:
            continue
        left = matches[0]["start"]
        r = matches[-1]["end"]
        u = max(w["uncertainty"] for w in matches)
        gain = 1.65 if u <= 0.12 else 0.0
        records.append(dict(text=text[a:b], left=left, right=r, uncertainty=u, db=gain))
        z = np.clip(np.minimum(t - left, r - t) / 0.04, 0, 1)
        mask = np.maximum(mask, gain * np.sin(z * np.pi / 2) ** 2)
    return (x.astype(float) / 32768) * 10 ** (mask / 20), records


def truepeak(x):
    return float(20 * np.log10(np.max(np.abs(resample_poly(x, 4, 1))) + 1e-12))


def safe_edges(y, w):
    # Do not cut quiet consonants or breath. Retain a guard and fade only near-silent tails.
    mask = np.flatnonzero(np.abs(y.astype(float)) > 64)
    verify(len(mask) > 0, "silence")
    start = max(0, min(int(mask[0]), round(w[0]["start"] * R)) - 480)
    stop = min(len(y), max(int(mask[-1]) + 1, round(w[-1]["end"] * R)) + 480)
    z = y[start:stop].copy()
    for side in [z, z[::-1]]:
        if np.max(abs(side[:120].astype(float))) <= 64:
            side[:120] = np.rint(side[:120] * np.linspace(0, 1, 120))
    return z, start, stop


def content(t, one, two):
    ref = fold(t)
    a, b = fold(one), fold(two)
    errors = [dist(ref, x) for x in (a, b)]
    pr = sy(ref)
    pa = sy(a)
    pb = sy(b)
    phones = [dist(pr, x) for x in (pa, pb)]
    eng = re.findall(r"[A-Za-z]+", t.lower())
    recognized = all(x in re.sub("[^a-z]", "", (one + " " + two).lower()) for x in eng)
    accepted = bool(min(errors) == 0 and len(a) == len(ref) == len(b) and recognized)
    ph_ok = bool(min(phones) == 0 and len(a) == len(ref) == len(b) and recognized)
    if re.search(r"\d", t):
        # Digits are absent from the Han-only phonetic projection. Check both
        # transcripts with the repository's numeric normalization instead.
        expected = normalize_content(t)
        converted = [normalize_content(v) for v in (one, two)]
        errors = [dist(expected, v) for v in converted]
        accepted = min(errors) == 0 and all(len(v) == len(expected) for v in converted)
        ph_ok = False
    return dict(
        exact=accepted, phonetic=ph_ok, english=recognized, errors=errors, phone_errors=phones
    )


def transcribe(net, x):
    stream = net.create_stream()
    stream.accept_waveform(R, x.astype("float32") / 32768)
    net.decode_stream(stream)
    return stream.result.text.strip()


class Checks:
    def __init__(self, root, source=MODEL_SHA):
        self.source = source
        import sherpa_onnx as so

        self.aligners = []
        self.meter = pyln.Meter(R)
        for name in ALIGNERS:
            cfg = so.ForcedAlignerConfig()
            cfg.options.beam = 60
            cfg.options.retry_beam = 3000
            folder = root / "align" / name
            cfg.model_dir = str(folder)
            cfg.lexicon = str(folder / "lexicon.txt")
            self.aligners.append(so.ForcedAligner(cfg))
        sense, para = root / "sense", root / "para"
        self.one = so.OfflineRecognizer.from_sense_voice(
            model=str(sense / "model.int8.onnx"),
            tokens=str(sense / "tokens.txt"),
            language="zh",
            use_itn=False,
            num_threads=3,
            provider="cpu",
        )
        self.two = so.OfflineRecognizer.from_paraformer(
            paraformer=str(para / "model.int8.onnx"), tokens=str(para / "tokens.txt"), num_threads=3
        )

    def process(self, job, raw, name, seed):
        y, sr = sf.read(io.BytesIO(raw), dtype="int16")
        verify(sr == R and y.ndim == 1 and len(y) > 0, "需要 16 kHz 单声道音频")
        t = job["text"]
        x = tempo(y, job["requested_speed"])
        words = align_script(self.aligners, x, t)
        adjusted, marks = stress(words, t, job["spans"], x)
        gain = min(-21.5 - self.meter.integrated_loudness(adjusted), -1.75 - truepeak(adjusted))
        sound = np.rint(adjusted * 32768 * 10 ** (gain / 20))
        verify(np.max(np.abs(sound)) < 32767, "音频过载")
        sound = sound.astype("int16")
        wav = pcm_bytes(sound)
        edge = bool(inspect_edges(wav)["passed"])
        a, b = transcribe(self.one, sound), transcribe(self.two, sound)
        qa = content(t, a, b)
        base = edge and all(assess_content(t, z)["passed"] for z in [a, b])
        ok = (qa["exact"] or qa["phonetic"]) and edge and len(y) / R < 24.8
        record = dict(
            name=name,
            seed=seed,
            source=self.source,
            text=t,
            speed=job["requested_speed"],
            asr=a,
            asr2=b,
            edge=edge,
            base_accepted=base,
            ok=ok,
            marks=marks,
            gain=gain,
            wav=hashlib.sha256(wav).hexdigest(),
            w=words,
            **qa,
        )
        return record, sound


def rank(pair):
    r = pair[0]
    error = min(r["errors"]) + min(r["phone_errors"]) + 0.3 * sum(r["errors"])
    return (
        not r["ok"],
        not r["edge"],
        not r["english"],
        not r["base_accepted"] if not r["ok"] else False,
        error if not r["ok"] else 0,
        r["name"],
    )


def stamp(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def assemble(schedule, takes, source=MODEL_SHA):
    samples, timeline, subs, review = [], [], [], []
    prev = cursor = 0
    for i, job in enumerate(schedule["jobs"]):
        key = job["key"]
        variants = takes[key]
        rec, y = min(variants, key=rank)
        verify(rec["source"] == source and rec["text"] == job["text"], key)
        verify(rec["speed"] == job["requested_speed"], key)
        w = rec["w"]
        x, start, _ = safe_edges(y, w)
        lo = round(w[0]["start"] * R) - start
        hi = round(w[-1]["end"] * R) - start
        # Preserve both phonetic edges even if a manual pause is shorter.
        pad = max(0, prev + round(job["gap"] * R) - lo - cursor)
        off = cursor + pad
        samples.extend([np.zeros(pad, dtype=np.int16), x])
        begin = off + lo
        if not rec["ok"] or abs((begin - prev) / R - job["gap"]) > 0.001:
            review.append(key)
        words = [
            dict(z, start=z["start"] + (off - start) / R, end=z["end"] + (off - start) / R)
            for z in w
        ]
        row = dict(
            job,
            start=begin / R,
            end=(off + hi) / R,
            actual_gap=(begin - prev) / R,
            take=rec["name"],
            ok=rec["ok"],
            words=words,
            marks=rec["marks"],
            candidates=[
                {k: v for k, v in r.items() if k not in ("w", "marks", "text")} for r, _ in variants
            ],
        )
        timeline.append(row)
        subs.append(f"{i + 1}\n{stamp(row['start'])} --> {stamp(row['end'])}\n{job['text']}\n")
        cursor, prev = off + len(x), off + hi
    samples.append(np.zeros(max(0, prev + round(schedule["tail"] * R) - cursor), dtype=np.int16))
    track = np.concatenate(samples)
    audio = pcm_bytes(track)
    report = dict(
        model=source,
        script_sha256=schedule["script_sha256"],
        seconds=len(track) / R,
        sha256=hashlib.sha256(audio).hexdigest(),
        timeline=timeline,
        review=review,
    )
    return audio, report, "\n".join(subs)


class Engine:
    def __init__(self, model, checks, source=MODEL_SHA):
        import torch
        from qwen_tts import Qwen3TTSModel

        verify(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "Dylan 需要支持 BF16 的 CUDA GPU",
        )
        self.checks = Checks(checks, source)
        self.net = Qwen3TTSModel.from_pretrained(
            str(model), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        cfg = self.net.model.config
        verify(
            cfg.tts_model_type == "custom_voice"
            and cfg.talker_config.spk_id["dylan"] == 2878
            and cfg.talker_config.spk_is_dialect["dylan"] == "beijing_dialect",
            "Dylan 配置不匹配",
        )

    def generate(self, batch, seed):
        import torch

        torch.manual_seed(seed)
        np.random.seed(seed)
        with torch.inference_mode():
            ys, sr = self.net.generate_custom_voice(
                text=[q["text"] for q in batch],
                language="Chinese",
                speaker="Dylan",
                instruct=[q["instruct"] for q in batch],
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
        verify(sr == 24000 and len(ys) == len(batch), "采样率或批量不匹配")
        for x in ys:
            verify(x.ndim == 1 and np.isfinite(x).all(), "无效的合成结果")
            y = resample_poly(x.astype(np.float32), 2, 3)
            y /= max(1.0, float(np.max(np.abs(y))) / 0.98)
            yield pcm_bytes(y, "FLAC")

    def perform(self, schedule, offset=0):
        jobs = schedule["jobs"]
        takes = {q["key"]: [] for q in jobs}
        for bank, attempts, delta in [
            ("first", [0], 0),
            ("retry", [1, 2], 0),
            ("retry2", [1, 2], 10000),
        ]:
            todo = [i for i, q in enumerate(jobs) if not any(r["ok"] for r, _ in takes[q["key"]])]
            if not todo:
                break
            for attempt in attempts:
                for i in range(0, len(todo), 8):
                    batch = [jobs[k] for k in todo[i : i + 8]]
                    seed = 959071 + offset + todo[i] + 1000 * attempt + delta
                    for q, raw in zip(batch, self.generate(batch, seed)):
                        result = self.checks.process(q, raw, bank + str(attempt), seed)
                        takes[q["key"]].append(result)
        return assemble(schedule, takes, self.checks.source)
