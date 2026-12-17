"""Download pinned dependencies and restore the classroom Dylan model (Python 3.11+)."""

import argparse
import hashlib
import json
import lzma
import shutil
import struct
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = json.loads(Path(__file__).with_name("files.json").read_bytes())
TALKER = "3b6e1b63e76e1ad54b9d22405b9bcd6d0fa2b1d98c5e1feec4ebadcf841a3f6b"
ASSEMBLED = "4326201a94701f974b269de704620718b3dffadb74b6ca17a27ec1f294d2a0c8"
ASR = {
    "sense": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07",
    "para": "sherpa-onnx-paraformer-zh-2024-03-09/resolve/906992d326ebf0c5171cde675aa0902be9e5bc6c",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(valid, reason):
    if not valid:
        raise ValueError(str(reason))


def url(item):
    group, name = item["group"], item["name"]
    if group in ASR:
        return "https://huggingface.co/csukuangfj/" + ASR[group] + "/" + name
    if group == "align":
        return "https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/" + name
    variant = {"base": "Base", "native": "CustomVoice"}[group]
    return (
        "https://modelscope.cn/api/v1/models/Qwen/Qwen3-TTS-12Hz-1.7B-"
        + variant
        + "/repo?Revision="
        + item["revision"]
        + "&FilePath="
        + name
    )


def obtain(folder, group, offline=False, name=None):
    files = [r for r in FILES if r["group"] == group and name in (None, r["name"])]
    require(files, group)
    for item in files:
        path = folder / item["name"]
        if path.name == "OpenMic09-DEBATE.zip" and not path.exists():
            path = folder / "OpenMic09-DEBATE (2).zip"
        if not path.exists():
            if offline or group == "share":
                raise FileNotFoundError(f"缺少 {path}，请查看 docs/DYLAN.md")
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + ".part")
            if not part.exists() or part.stat().st_size != item["size"]:
                subprocess.run(
                    [
                        "curl",
                        "-fSL",
                        "--retry",
                        "3",
                        "--connect-timeout",
                        "25",
                        "-C",
                        "-",
                        "-o",
                        str(part),
                        url(item),
                    ],
                    check=True,
                )
            require(sha(part) == item["sha"], f"校验失败，请移走后重试 {part}")
            part.replace(path)
        require(path.stat().st_size == item["size"] and sha(path) == item["sha"], path)
        if group == "align":
            extract_aligner(path)
    return folder


def extract_aligner(archive):
    folder = archive.parent / archive.name.split(".")[0]
    with tarfile.open(archive) as z:
        for entry in z:
            if not entry.isfile() or entry.name.endswith(".wav"):
                continue
            dst = archive.parent / entry.name
            require(dst.resolve().is_relative_to(folder.resolve()), entry.name)
            dst.parent.mkdir(exist_ok=True, parents=True)
            with z.extractfile(entry) as reader, dst.open("wb") as writer:
                shutil.copyfileobj(reader, writer)


def header(f):
    raw = f.read(8)
    (length,) = struct.unpack("<Q", raw)
    require(0 < length < 10**8, "safetensors header")
    buf = f.read(length)
    return raw + buf, json.loads(buf)


def entries(fields):
    return sorted(
        (k for k in fields if k != "__metadata__"), key=lambda k: fields[k]["data_offsets"][0]
    )


def reconstruct(base, package, output):
    """Apply modular BF16 word differences by tensor name, preserving original file header."""
    import numpy as np

    with base.open("rb") as orig, lzma.open(package) as delta, output.open("xb") as dest:
        require(delta.read(64).decode() == sha(base), "CustomVoice revision")
        require(delta.read(64).decode() == TALKER, "Talker revision")
        native_head, native = header(orig)
        head, fields = header(delta)
        hasher = hashlib.sha256(head)
        dest.write(native_head)
        require(set("talker." + k for k in entries(fields)) == set(entries(native)), "tensor names")
        for key in entries(fields):
            item, ref = fields[key], native["talker." + key]
            require(item["dtype"] == ref["dtype"] == "BF16" and item["shape"] == ref["shape"], key)
            lo, hi = ref["data_offsets"]
            require(hi - lo == item["data_offsets"][1] - item["data_offsets"][0], key)
            orig.seek(len(native_head) + lo)
            dest.seek(len(native_head) + lo)
            for offset in range(lo, hi, 2**22):
                size = min(hi - offset, 2**22)
                x = np.frombuffer(orig.read(size), "<u2")
                y = np.frombuffer(delta.read(size), "<u2")
                require(x.size == y.size == size // 2, key)
                buf = (x + y).astype("<u2", copy=False).tobytes()
                dest.write(buf)
                hasher.update(buf)
        require(not delta.read(1) and hasher.hexdigest() == TALKER, "Talker checksum")
    require(sha(output) == ASSEMBLED, "Dylan checksum")


def publish(native, destination, writer, expected=None):
    require(not destination.exists(), f"请指定空的新目录，已存在 {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "dylan"
        folder.mkdir()
        for item in FILES:
            if item["group"] == "native" and item["name"] != "model.safetensors":
                target = folder / item["name"]
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(native / item["name"], target)
        target = folder / "model.safetensors"
        writer(target)
        digest = sha(target)
        require(expected in (None, digest), "Dylan checkpoint")
        (folder / "manifest9.json").write_text(
            json.dumps({"arm": "dylan", "assembled": digest}, indent=2), encoding="utf8"
        )
        folder.rename(destination)
        print("Dylan", digest, destination)


def training_data(source, destination):
    obtain(source, "share", True, "OpenMic09-DEBATE.zip")
    archive = source / "OpenMic09-DEBATE.zip"
    if not archive.exists():
        archive = source / "OpenMic09-DEBATE (2).zip"
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            p = destination / n
            require(p.resolve().is_relative_to(destination.resolve()), n)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(n))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["model", "checks", "train", "all", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT / "artifacts/dylan")
    parser.add_argument("--native", type=Path, help="Existing clean CustomVoice dir")
    parser.add_argument("--share", type=Path, help="Team downloads folder")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    team = args.share or root / "downloads"
    if args.task == "verify":
        obtain(team, "share", True)
    if args.task in ("model", "train", "all"):
        if args.task != "train":
            obtain(team, "share", True, "dylan.delta.xz")
        native = obtain(args.native or root / "native9/base", "native", args.offline)
        if args.task != "train":
            target = root / "models/dylan"
            if target.exists():
                require(sha(target / "model.safetensors") == ASSEMBLED, "existing model")
                for item in FILES:
                    if item["group"] == "native" and item["name"] != "model.safetensors":
                        require(sha(target / item["name"]) == item["sha"], item["name"])
            else:
                publish(
                    native,
                    target,
                    lambda p: reconstruct(native / "model.safetensors", team / "dylan.delta.xz", p),
                    ASSEMBLED,
                )
        else:
            require(not args.native, "train uses root/native9/base")
            training_data(team, root / "data")
            obtain(root / "base", "base", args.offline)
    if args.task in ("all", "checks"):
        for group in ("align", "sense", "para"):
            obtain(root / "checks" / group, group, args.offline)
    print("Verified", args.task)


if __name__ == "__main__":
    main()
