"""读取内置白 QZK 或显式指定的同版谱面。以 MA2 的原始 tick 为准。"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from pathlib import Path

DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / "assets" / "000799_04.ma2"
BAR = 384
BEAT = 96
SHAPE = {
    "SI_": "-", "SV_": "v", "SUL": "p", "SUR": "q", "SSL": "s",
    "SSR": "z", "SXL": "pp", "SXR": "qq", "SF_": "w",
}
HEADS = {"TAP", "BRK", "HLD", "STR", "BST"}
SLIDES = set(SHAPE) | {"SCL", "SCR", "SLL", "SLR"}


def number(value):
    return f"{value:.8f}".rstrip("0").rstrip(".")


def fraction(ticks):
    value = Fraction(ticks, BAR)
    return f"{value.denominator}:{value.numerator}"


def shape(kind, button):
    if kind in ("SCL", "SCR"):
        clockwise = kind == "SCR"
        return ">" if clockwise == (button in (1, 2, 7, 8)) else "<"
    if kind in ("SLL", "SLR"):
        mid = (button - 1 + (2 if kind == "SLR" else -2)) % 8 + 1
        return f"V{mid}"
    return SHAPE[kind]


@dataclass
class Template:
    heads: dict
    slides: dict
    tempos: dict
    total: int

    @classmethod
    def read(cls, path):
        data = Path(path).read_text(encoding="utf-8").lstrip("\ufeff")
        if "\ufffd" in data:
            raise ValueError("原谱出现无效字符，已停止")
        tempos, slides, headers = {}, {}, {}
        heads = defaultdict(list)
        counts = Counter()
        for line in data.splitlines():
            if not line.strip():
                continue
            tag, *args = line.split()
            if tag in ("T_NUM_ALL", "RESOLUTION"):
                headers[tag] = int(args[0])
            elif tag == "BPM":
                tempos[int(args[0]) * BAR + int(args[1])] = float(args[2])
            elif tag in HEADS or tag in SLIDES:
                bar, pos, button, *extra = map(int, args)
                t, key = bar * BAR + pos, button + 1
                counts[tag] += 1
                if tag in HEADS:
                    heads[t].append((key, tag, *extra))
                else:
                    wait, duration, end = extra
                    if (t, key) in slides:
                        raise ValueError("原谱出现非白 QZK 的一头多轨")
                    slides[t, key] = (tag, wait, duration, end + 1)
        stars = {(t, k) for t, group in heads.items() for k, tag, *_ in group if tag in ("STR", "BST")}
        ok = (
            headers.get("RESOLUTION") == BAR and headers.get("T_NUM_ALL") == sum(counts.values()) == 1181
            and counts["TAP"] == 668 and counts["BRK"] == 72 and counts["HLD"] == 19
            and counts["BST"] == 18 and counts["STR"] == 193 and stars == slides.keys()
            and min(heads) == 8 * BEAT and max(heads) == 145 * BAR
            and slides.get((83 * BAR + 192, 8)) == ("SI_", 32 * BEAT, 48, 4)
            and slides.get((145 * BAR, 1)) == ("SF_", 12 * BEAT, BEAT, 5)
            and tempos.get(0) == 257 and len(tempos) == 7
        )
        if not ok:
            raise ValueError("模板与白 QZK 不符。请选择标准谱 music000799/000799_04.ma2（1181 判定）")
        return cls(dict(heads), slides, dict(sorted(tempos.items())), sum(counts.values()))

    def end_of(self, tick, note):
        key, kind, *extra = note
        if kind == "HLD":
            return tick + extra[0]
        if kind in ("STR", "BST"):
            _, wait, duration, _ = self.slides[tick, key]
            return tick + wait + duration
        return tick

    @property
    def end_tick(self):
        return max(self.end_of(t, n) for t, group in self.heads.items() for n in group)

    def portion(self, start, stop):
        """截取半开区间。任何跨界的滑轨或长押都会使切点无效。"""
        groups, tracks = {}, {}
        for t, group in self.heads.items():
            if t >= stop:
                continue
            end = max(self.end_of(t, n) for n in group)
            if t < start:
                if end > start:
                    raise ValueError("切入点有未结束的长押或滑轨")
                continue
            if end > stop:
                raise ValueError("切出点有未结束的长押或滑轨")
            groups[t-start] = group
            for key, *_ in group:
                if (t, key) in self.slides:
                    tracks[t-start, key] = self.slides[t, key]
        return Template(groups, tracks, {}, sum(map(len, groups.values())) + len(tracks))

    def render(self, clock):
        # 仅用实际事件需要的网格。最后几拍的 1/64 与中段的 1/24 不作近似。
        rows = defaultdict(dict)
        for tick in sorted(set(self.heads) | set(clock)):
            prefix = ""
            if tick in clock:
                prefix = f"({number(clock[tick])})"
            group = []
            for k, tag, *extra in sorted(self.heads.get(tick, [])):
                note = str(k) + ("b" if tag in ("BST", "BRK") else "")
                if tag == "HLD":
                    note += f"h[{fraction(extra[0])}]"
                if tag in ("STR", "BST"):
                    kind, wait, duration, end = self.slides[tick, k]
                    timing = fraction(duration)
                    if wait != BEAT:
                        # Simai 的 ## 两边使用秒。保留拍数需要按目标 BPM 重算。
                        timing = number(seconds(clock, tick, tick + wait)) + "##" + number(
                            seconds(clock, tick + wait, tick + wait + duration))
                    note += f"{shape(kind, k)}{end}[{timing}]"
                group.append(note)
            bar, sub = divmod(tick, BAR)
            rows[bar][sub] = prefix + "/".join(group)
        body = []
        for bar in range(self.end_tick // BAR + 1):
            row = rows[bar]
            unit = gcd(BAR, *row.keys())
            grid = f"{{{BAR // unit}}}"
            items = [row.get(i, "") for i in range(0, BAR, unit)]
            if items[0].startswith("("):
                bpm, _, tail = items[0].partition(")")
                items[0] = bpm + ")" + grid + tail
            else:
                items[0] = grid + items[0]
            body.append(",".join(items) + ",")
        return "\n".join(body) + "\nE\n"


def seconds(clock, first, last):
    result = 0.0
    current = clock[0]
    for tick, tempo in clock.items():
        if tick >= last:
            break
        if tick > first:
            result += (tick - first) * 60 / (BEAT * current)
            first = tick
        current = tempo
    return result + (last - first) * 60 / (BEAT * current) if last > first else result
