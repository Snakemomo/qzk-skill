"""按歌曲乐句重排白 QZK，音频保留原始字节。"""
import argparse
import math
from pathlib import Path
import json
import sys

sys.dont_write_bytecode = True

try:
    import numpy as np
except ImportError:
    sys.exit("请使用已安装 NumPy 的 Python 3.10 或更高版本运行此脚本。")

import media
from arrange import Music, plan, assemble
from rhythm import analyse, grid
from white import BAR, DEFAULT_SOURCE, Template, number, seconds

CREDIT = "Garakuta Scramble! / 月宫奈奈（套谱）"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="输入音频文件或只含一首曲子的目录")
    parser.add_argument("--out", type=Path, help="新建的输出曲目目录，默认与输入并列")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="可选，指定同版 MA2 代替技能内置的白 QZK 谱面")
    parser.add_argument("--bpm", type=float, help="锁定音频的基础 BPM，仍按倍速关系转成谱面 BPM")
    parser.add_argument("--chart-bpm", type=float, help="直接指定谱面起始 BPM")
    parser.add_argument("--first", type=float, help="指定原音频的首押秒数")
    parser.add_argument("--steady", action="store_true", help="全程只用测得的主速度，关闭局部变速跟踪")
    parser.add_argument("--report", action="store_true", help="附带各段采音和原谱位置的 qzk-map.json")
    parser.add_argument("--title", help="曲名")
    parser.add_argument("--artist", help="曲师")
    opts = parser.parse_args()
    for value in (opts.bpm, opts.chart_bpm):
        if value is not None and not (20 <= value <= 600):
            parser.error("BPM 需要在 20 到 600 之间")
    if opts.first is not None and (opts.first < 0 or not math.isfinite(opts.first)):
        parser.error("--first 需要是非负的秒数")
    return opts


def target(src, requested):
    if requested is not None:
        folder = requested.expanduser().resolve()
        if folder.exists():
            raise ValueError(f"输出目录已存在，保留原内容。请换一个新路径。{folder}")
        return folder
    base = src
    if src.is_file():
        in_song = src.stem.lower() == "track" and src.with_name("maidata.txt").is_file()
        base = src.parent if in_song else src.with_suffix("")
    name = f"{base.name} [白QZK]"
    folder = base.parent / name
    index = 2
    while folder.exists():
        folder = base.parent / f"{name} ({index})"
        index += 1
    return folder


def clean(value):
    if "\ufffd" in value:
        raise ValueError("曲目信息出现无效字符，请检查 UTF-8 编码或指定 --title 与 --artist")
    return " ".join(value.split()).replace("&", "＆").replace("\x00", "")


def mapping(music, uses, offset, chart, original, digest):
    parts, used = [], set()
    lead = round((music.anchor-offset)*BAR/music.bar)
    for u in uses:
        block = u.block
        lo, hi = block.start*BAR, block.end*BAR-block.trim
        used.update(lo+t for t in block.notes.heads)
        parts.append(dict(
            at_seconds=round(music.time(u.at), 6),
            last_seconds=round(music.time(u.at+block.notes.end_tick/BAR), 6),
            target_tick=lead+u.at*BAR, source_start=lo, source_stop=hi,
            source_bar=block.start, name=block.name, focus=u.focus, reason=u.reason,
            omitted_ticks=[t for t in original.heads if lo<=t<hi and t-lo not in block.notes.heads],
            notes=block.notes.total))
    saved = sum(len(original.heads[t]) for t in used)+sum(t in used for t,k in original.slides)
    return dict(audio_sha256=digest, bpm=music.bpm, first=offset, bar_ticks=BAR,
                tempo_by_tick=chart.tempos,
                original_notes=original.total, omitted=original.total-saved,
                reused=chart.total-saved, total=chart.total, sections=parts)


def generate(opts):
    if not opts.source.is_file():
        if opts.source == DEFAULT_SOURCE:
            raise ValueError("缺少内置白谱 assets/000799_04.ma2，请完整解压 qzk 技能包")
        raise ValueError(f"找不到 --source 指定的白 QZK 谱面 {opts.source}")
    original = Template.read(opts.source)
    src = media.locate(opts.audio)
    folder = target(opts.audio.expanduser().resolve(), opts.out)
    title, artist, cover, hint = media.metadata(src)
    title, artist = clean(opts.title or title), clean(opts.artist or artist)
    pulse = analyse(media.mono(src), opts.bpm)
    offset, anchor, clock = grid(pulse, hint, opts.first, opts.chart_bpm,
                                 not opts.steady and opts.bpm is None)
    music = Music(pulse, anchor, clock)
    bpm = music.bpm
    uses = plan(music, original)
    chart = assemble(music, uses, offset)
    simai = (f"&title={title} [白QZK]\n&artist={artist}\n&first={number(offset)}\n"
             f"&wholebpm={number(bpm)}\n&des={CREDIT}\n\n&lv_6=14+\n&des_6={CREDIT}\n"
             f"&inote_6={chart.render(chart.tempos)}")
    folder.mkdir(parents=True, exist_ok=False)
    audio = folder / ("track" + src.suffix)
    digest = media.copy_exact(src, audio)
    if cover:
        media.copy_exact(cover, folder / "bg.jpg")
    result = folder / "maidata.txt"
    with result.open("x", encoding="utf-8", newline="\n") as f:
        f.write(simai)
    report = mapping(music, uses, offset, chart, original, digest)
    if opts.report:
        with (folder / "qzk-map.json").open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"已生成 {result}")
    print(f"{title} · {artist} ｜ Re:MASTER ｜ {chart.total} 判定 ｜ {len(chart.slides)} 条滑轨")
    print(f"音频 BPM {number(pulse.bpm)} → 谱面 BPM {number(bpm)} ｜ 原曲 {pulse.duration:.4f} 秒")
    print(f"首押 {offset + seconds(chart.tempos,0,min(chart.heads)):.4f} 秒，"
          f"末判定 {offset + seconds(chart.tempos,0,chart.end_tick):.4f} 秒。")
    if len(chart.tempos) > 1:
        print(f"检测到多段拍速，谱面分 {len(chart.tempos)} 段跟拍，渐变段为近似值。")
    print(f"共取 {len(uses)} 段。白谱原有 {original.total} 个判定，"
          f"舍去 {report['omitted']} 个，复用 {report['reused']} 个。")
    for part in report["sections"]:
        if part["reason"] in ("强段引用","停顿后重入","长尾声","高速尾句"):
            print(f"{part['at_seconds']:.3f}–{part['last_seconds']:.3f} 秒 ｜ {part['name']}")
    print(f"音轨逐字节复制并校验通过。SHA-256 {digest}")
    if audio.suffix.lower() not in (".mp3",".ogg",".wav"):
        print(f"音频保留为 {audio.name}，请留意播放器对原格式的兼容性。")
    if pulse.duration < 4 or pulse.confidence < .20:
        print("节拍置信度较低。请复听起拍、转段和尾声，必要时用 --bpm 与 --first 校正。")


if __name__ == "__main__":
    try:
        generate(arguments())
    except (ValueError, OSError) as exc:
        sys.exit(f"生成失败。{exc}")
