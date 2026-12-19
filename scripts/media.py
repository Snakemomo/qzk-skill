"""分析音频只读。曲包中的音轨按字节复制，保留原始格式与标签。"""
import json
import hashlib
import re
import shutil
import subprocess

import numpy as np

from rhythm import RATE

AUDIO_EXTS = (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".aac", ".opus", ".wma", ".aiff", ".webm", ".mp4")


def locate(path):
    src = path.expanduser().resolve(strict=True)
    if src.is_file():
        return src
    songs = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    tracks = [p for p in songs if p.stem.lower() == "track"]
    candidates = tracks or songs
    if len(candidates) != 1:
        raise ValueError("目录中没有唯一可选的音频，请指定文件路径")
    return candidates[0]


def query(cmd):
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"{cmd[0]} 执行失败。{msg[-500:]}")
    return proc.stdout


def metadata(src):
    result = query(["ffprobe", "-v", "error", "-show_entries", "format_tags=title,artist",
                    "-of", "json", str(src)])
    tags = json.loads(result.decode("utf-8")).get("format", {}).get("tags", {})
    tags = {k.lower(): v.strip() for k, v in tags.items() if v.strip()}
    is_track = src.stem.lower() == "track"
    offset = None
    old = src.with_name("maidata.txt")
    if is_track and old.is_file():
        for row in old.read_text(encoding="utf-8").lstrip("\ufeff").splitlines():
            name, _, value = row.partition("=")
            if name == "&first" and re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value.strip()):
                offset = float(value)
            if name in ("&title", "&artist") and value.strip():
                tags.setdefault(name[1:], value.strip())
    title = tags.get("title") or (src.parent.name if is_track else src.stem)
    cover = src.with_name("bg.jpg") if is_track else src.with_suffix(".jpg")
    return title, tags.get("artist", "Unknown"), cover if cover.is_file() else None, offset


def mono(src):
    raw = query(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-map", "0:a:0",
                 "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"])
    return np.frombuffer(raw, dtype="<f4")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_exact(source, destination):
    with source.open("rb") as inp, destination.open("xb") as out:
        shutil.copyfileobj(inp, out)
    expected = digest(source)
    if digest(destination) != expected:
        raise ValueError(f"副本 SHA-256 校验未通过。{destination}")
    return expected
