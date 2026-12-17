"""Qwen3-TTS 12 Hz Mandarin, offline full-text prefix and causal loss construction."""

from pathlib import Path
import json
import math
import hashlib
import time
import os
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from qwen_tts import Qwen3TTSModel
from safetensors.torch import save_file, load_file
from prepare import obtain, publish, entries, header as file_header
import random
import gc
import argparse
from bitsandbytes.optim import AdamW8bit

A = Path("out")
data = Path("data")


def readrows(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf8").splitlines() if x]


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf8")


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load():
    return Qwen3TTSModel.from_pretrained(
        "./base", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )


def audio(p):
    x, s = sf.read(str(p), dtype="float32")
    assert x.ndim == 1
    g = math.gcd(s, 24000)
    return resample_poly(x, 24000 // g, s // g).astype("float32")


def words(q, side):
    t = q["text"]
    if side == "bare":
        return t + "。"
    i = q[side]
    return t[:i] + "，" + t[i:] + "。"


def tok(net, t):
    return net._tokenize_texts([net._build_assistant_text(t)])[0][0]


def header(net, ids, vector):
    # Match the public non_streaming_mode=True Chinese x-vector-only generation path.
    t = net.model.talker
    cfg = net.model.config
    c = cfg.talker_config
    ce = t.get_input_embeddings()

    def z(v):
        return torch.tensor(v, dtype=torch.long, device=ids.device)

    def tx(x):
        return t.text_projection(t.get_text_embeddings()(x[None]))[0]

    bos, eos, pad = tx(
        z([cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id])
    ).unbind(0)
    tags = ce(
        z(
            [
                c.codec_think_id,
                c.codec_think_bos_id,
                c.codec_language_id["chinese"],
                c.codec_think_eos_id,
            ]
        )
    )
    empty, go = ce(z([c.codec_pad_id, c.codec_bos_id])).unbind(0)
    role = tx(ids[:3])
    text = tx(ids[3:-5])
    # In the code prefix, the final pad receives tts_bos and the speaker receives tts_pad.
    h = torch.cat(
        [
            role,
            pad + tags,
            (vector.to(pad) + pad)[None],
            (bos + empty)[None],
            text + empty,
            (eos + empty)[None],
            (pad + go)[None],
        ],
        0,
    )
    return h, pad


def compute(net, entries, mode="cut", secondary=True):
    t = net.model.talker
    enc = [header(net, k[mode], k["vector"]) for k in entries]
    codes = [q["codes"] for q in entries]
    lens = [len(c) for c in codes]
    cc = torch.cat(codes)
    records = [t.get_input_embeddings()(cc[:, 0])] + [
        layer(cc[:, j + 1]) for j, layer in enumerate(t.code_predictor.get_input_embeddings())
    ]
    assert len(records) == 16
    frames = torch.stack(records, dim=0).sum(0).split(lens, dim=0)
    x = []
    ix = []
    for row, ((h, pad), f) in enumerate(zip(enc, frames)):
        x.append(torch.cat([h, f + pad], 0))
        ix.append((row, len(h) - 1, len(f)))
    inp = nn.utils.rnn.pad_sequence(x, batch_first=True)
    device = inp.device
    mask = (
        torch.arange(inp.size(1), device=device)[None, :]
        < torch.tensor([len(row) for row in x], device=device)[:, None]
    ).long()
    out = t(
        inputs_embeds=inp,
        attention_mask=mask,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    hs = out.hidden_states[0][-1]
    logits = torch.cat([out.logits[i, s : s + n + 1] for i, s, n in ix], 0).float()
    targets = torch.cat([F.pad(c[:, 0], (0, 1), value=t.config.codec_eos_token_id) for c in codes])
    ce = F.cross_entropy(logits, targets, reduction="none")
    lengths = [n + 1 for n in lens]
    per = torch.stack([a.mean() for a in ce.split(lengths)])
    if not secondary:
        return per
    lc = ce.sum() / ce.numel()
    # Each row predicting residuals at frame j is the state that predicted its first code.
    prior = torch.cat([hs[i, s : s + n] for i, s, n in ix], 0)
    preds, _ = t.forward_sub_talker_finetune(cc, prior)
    second = (
        F.cross_entropy(preds.float().flatten(0, 1), cc[:, 1:].flatten(), reduction="none")
        .view(-1, 15)
        .mean(1)
    )
    ls = second.sum() / second.numel()
    return lc + 0.3 * ls, lc.detach(), ls.detach()


@torch.inference_mode()
def encode():
    net = load()
    rows = readrows(data / "pairs.jsonl")
    model = net.model
    print("model", sum(p.numel() for p in model.talker.parameters()))
    S = Path("cache")
    S.mkdir(exist_ok=True)

    def wave(r):
        p = data / "clips" / (r["key"] + ".flac")
        assert digest(p) == r["flac_sha"]
        return audio(p)

    lookup = {r["key"]: r for r in rows}
    refs = {}
    for ref in sorted(set(q["ref"] for q in rows)):
        refs[ref] = model.extract_speaker_embedding(wave(lookup[ref]), 24000).cpu()
    st = time.time()
    lengths = []
    for i, q in enumerate(rows):
        r = lookup[q["ref"]]
        assert (
            r["speaker"] == q["speaker"] and r["group"] != q["group"] and r["split"] == q["split"]
        )
        p = S / (q["key"] + ".safetensors")
        if not p.exists():
            codes = model.speech_tokenizer.encode(wave(q), sr=24000).audio_codes[0].long().cpu()
            assert (
                codes.ndim == 2
                and codes.size(1) == 16
                and abs(len(codes) - q["seconds"] * 12.5) < 2
            )
            d = {side: tok(net, words(q, side)).cpu() for side in ("cut", "alt", "bare")}
            assert not torch.equal(d["cut"], d["alt"])
            d.update(codes=codes, vector=refs[q["ref"]])
            save_file({k: v.contiguous() for k, v in d.items()}, str(p))
        lengths.append(len(load_file(str(p))["codes"]))
        if i % 100 == 0:
            print(i, round(time.time() - st, 1))
    dump(
        A / "cache.json",
        dict(
            n=len(rows),
            frames=sum(lengths),
            maximum=max(lengths),
            manifest=digest(data / "pairs.jsonl"),
            reference_count=len(refs),
        ),
    )
    print("ENCODED", len(rows))


SEED = 973103


def items(split):
    rows = [r for r in readrows(data / "pairs.jsonl") if r["split"] == split]
    ans = []
    for r in rows:
        s = load_file("cache/" + r["key"] + ".safetensors", device="cuda:0")
        s.update({k: r[k] for k in ["key", "group", "pair", "speaker", "split"]})
        ans.append(s)
    return ans


@torch.no_grad()
def evaluate(net, rs, conds=("cut", "alt", "bare")):
    net.model.talker.eval()
    rows = []
    for i in range(0, len(rs), 8):
        entries = rs[i : i + 8]
        outs = []
        for q in entries:
            outs.append({k: q[k] for k in ["key", "group", "pair", "speaker", "split"]})
        for mode in conds:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                full = compute(net, entries, mode=mode, secondary=False)
            for o, f in zip(outs, full.tolist()):
                o[mode] = f
        rows.extend(outs)
    return rows


def bytext(rows, field):
    return float(
        np.mean(
            [
                np.mean([x[field] for x in rows if x["group"] == g])
                for g in sorted(set(x["group"] for x in rows))
            ]
        )
    )


def prepare(net):
    m = net.model
    if getattr(m, "speaker_encoder", None) is not None:
        m.speaker_encoder.cpu().requires_grad_(False)
    m.speech_tokenizer.model.cpu().requires_grad_(False)
    t = m.talker
    t.requires_grad_(True).float()
    gc.collect()
    torch.cuda.empty_cache()
    return t


def train():
    run, bsize = "dylan", 8
    assert json.loads((A / "cache.json").read_text())["manifest"] == digest(data / "pairs.jsonl")
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net = Qwen3TTSModel.from_pretrained(
        "./native9/base", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    cfg = net.model.talker.config
    assert cfg.spk_id["dylan"] == 2878 and cfg.spk_is_dialect["dylan"] == "beijing_dialect"
    protected = sorted(set(cfg.spk_id.values()) | {cfg.codec_language_id["beijing_dialect"]})
    original = net.model.talker.get_input_embeddings().weight.detach()[protected].float().clone()
    assert json.loads(Path("native9/base/speech_tokenizer/config.json").read_bytes()) == json.loads(
        Path("base/speech_tokenizer/config.json").read_bytes()
    )
    assert digest("native9/base/speech_tokenizer/model.safetensors") == digest(
        "base/speech_tokenizer/model.safetensors"
    )
    t = prepare(net)
    P = A / run
    P.mkdir(exist_ok=True)
    train, dev = items("train"), items("dev")
    assert len(train) == 1080 and len(dev) == 126
    rows = evaluate(net, dev)
    dump(A / "native_dev.json", rows)
    print("native dev", bytext(rows, "cut"))
    opt = AdamW8bit(t.parameters(), lr=2e-6, weight_decay=0.01, betas=(0.9, 0.999))
    groups = {
        "all": sum(p.numel() for p in t.parameters()),
        "residual": sum(p.numel() for p in t.code_predictor.parameters()),
    }
    print(run, groups)
    log = []
    evals = []
    best = float("inf")
    start = time.time()
    updates = 0
    for epoch in (1, 2):
        order = list(range(len(train)))
        random.Random(SEED + epoch).shuffle(order)
        dump(P / f"order{epoch}.json", [train[i]["key"] for i in order])
        t.train()
        for ix in range(0, len(order), 8):
            tic = time.time()
            updates += 1
            lr = 2e-6 * min(updates / 12, 1.0) * (0.75 + 0.25 * math.cos(math.pi * updates / 270))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            v = []
            for j in range(ix, ix + 8, bsize):
                examples = [train[k] for k in order[j : j + bsize]]
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    loss, primary, secondary = compute(net, examples)
                (loss * (bsize / 8)).backward()
                v.append(torch.stack([loss.detach(), primary, secondary]))
            if updates == 1:
                missing = [k for k, p in t.named_parameters() if p.grad is None]
                assert not missing, missing
                dump(
                    P / "gradients.json",
                    {
                        k: dict(params=p.numel(), grad=float(p.grad.norm()))
                        for k, p in t.named_parameters()
                    },
                )
            gn = nn.utils.clip_grad_norm_(t.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                t.get_input_embeddings().weight[protected] = original
            value, one, more = torch.stack(v).mean(dim=0).tolist()
            rec = dict(
                step=updates,
                epoch=epoch,
                lr=lr,
                loss=value,
                primary=one,
                residual=more,
                grad_norm=float(gn),
                seconds=time.time() - tic,
                peak_gb=torch.cuda.max_memory_allocated() / 2**30,
            )
            log.append(rec)
            if updates % 15 == 0 or updates == 1:
                dump(P / "training.json", log)
                print(
                    run,
                    updates,
                    "loss",
                    round(value, 4),
                    "grad",
                    round(float(gn), 2),
                    "seconds",
                    round(time.time() - start, 2),
                    "peak_GiB",
                    round(rec["peak_gb"], 2),
                )
        opt.zero_grad(set_to_none=True)
        rows = evaluate(net, dev)
        dump(P / f"dev{epoch}.json", rows)
        score = bytext(rows, "cut")
        e = dict(
            epoch=epoch,
            dev=score,
            swapped=bytext(rows, "alt"),
            bare=bytext(rows, "bare"),
            updates=updates,
        )
        evals.append(e)
        print(e)
        if score < best:
            best = score
            winner = epoch
            target = Path(run + ".safetensors")
            state = {k: p.detach().bfloat16().contiguous().cpu() for k, p in t.state_dict().items()}
            assert torch.equal(t.get_input_embeddings().weight[protected], original)
            dump(
                P / "speaker.json",
                dict(protected=protected, dylan=2878, dialect="beijing_dialect", unchanged=True),
            )
            source = "Qwen3-TTS-12Hz-1.7B-" + "CustomVoice"
            save_file(
                state,
                str(target),
                metadata={"source": source, "epoch": str(epoch), "objective": run},
            )
            del state
        dump(
            P / "result.json",
            dict(
                arm=run,
                params=groups,
                epochs=evals,
                selected=winner,
                batch=bsize,
                accumulation=8 // bsize,
                seed=SEED,
                elapsed=time.time() - start,
            ),
        )
    print("DONE", run, winner, round(time.time() - start, 2))
    publish(Path("native9/base"), Path("models/dylan"), assemble_trained)


def assemble_trained(target):
    """Write a fresh CustomVoice export in native tensor order."""
    with (
        Path("dylan.safetensors").open("rb") as ckpt,
        Path("native9/base/model.safetensors").open("rb") as src,
        target.open("xb") as dest,
    ):
        base_head, config = file_header(src)
        head, trained = file_header(ckpt)
        assert trained["__metadata__"]["objective"] == "dylan"
        assert set(entries(config)) == {"talker." + k for k in entries(trained)}
        dest.write(base_head)
        for key in entries(config):
            item = trained[key.removeprefix("talker.")]
            assert (
                config[key]["shape"] == item["shape"]
                and item["dtype"] == config[key]["dtype"] == "BF16"
            )
            begin, end = item["data_offsets"]
            assert dest.tell() == len(base_head) + config[key]["data_offsets"][0]
            ckpt.seek(len(head) + begin)
            for start in range(begin, end, 2**22):
                dest.write(ckpt.read(min(end - start, 2**22)))
            assert dest.tell() == len(base_head) + config[key]["data_offsets"][1]


@torch.inference_mode()
def heldout():
    """Measure comma discrimination on the untouched speakers and texts."""
    net = Qwen3TTSModel.from_pretrained(
        "./native9/base", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    ids = json.loads((A / "dylan/speaker.json").read_bytes())["protected"]
    before = net.model.talker.get_input_embeddings().weight[ids].clone()
    test = items("test")
    assert len(test) == 110
    for arm in ("native", "dylan"):
        if arm == "dylan":
            net.model.talker.load_state_dict(
                load_file("dylan.safetensors", device="cpu"), strict=True
            )
            assert torch.equal(before, net.model.talker.get_input_embeddings().weight[ids])
        rows = evaluate(net, test)
        dump(A / f"{arm}_test.json", rows)
        print(arm, "alt - cut", bytext(rows, "alt") - bytext(rows, "cut"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("encode", "train", "test"))
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    os.chdir(args.root.resolve())
    A.mkdir(exist_ok=True)
    obtain(Path("base"), "base", offline=True)
    obtain(Path("native9/base"), "native", offline=True)
    if args.step == "test":
        heldout()
    elif args.step == "encode":
        if Path("cache").exists():
            raise FileExistsError("Use a fresh training directory")
        encode()
    else:
        if Path("dylan.safetensors").exists() or Path("models/dylan").exists():
            raise FileExistsError("Use a fresh training directory")
        train()


if __name__ == "__main__":
    main()
