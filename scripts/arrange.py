"""按原曲的节拍、强弱、停顿与重复乐句，从白 QZK 选完整手法。"""
from dataclasses import dataclass
import math

import numpy as np

from rhythm import FPS, peaks
from white import BAR, BEAT, Template, seconds

SLOTS = 16


def scale(values, floor=.01):
    a, b = np.percentile(values, [10, 90])
    width = max(b-a, floor)
    return np.clip(.5 + (values-(a+b)/2)/width, 0, 1)


class Music:
    """每格为一个谱面小节，每个小节另存 16 个位置上的分频音头。"""
    def __init__(self, pulse, anchor, clock):
        self.clock = clock
        self.bpm = clock[0]
        self.fastest = max(clock.values())
        self.anchor = anchor
        self.bar = 240/self.bpm
        self.stop = min(pulse.duration-.015, pulse.finish+.090)
        spans = np.empty(max(1, math.ceil((self.stop-anchor)*self.fastest/240)+2))
        for bar, speed in clock.items():
            spans[bar:] = 240/speed
        self.times = anchor + np.r_[0., spans.cumsum()]
        self.count = max(1, int(np.sum(self.times[:-1]+spans*.03 < self.stop)))
        self.ends = np.minimum(np.rint(self.times[:self.count+1]*FPS), len(pulse.flux)).astype(int)
        t = self.times[:self.count,None]+spans[:self.count,None]*(np.arange(SLOTS)/SLOTS)
        self.hits = np.stack([peaks(v, t) for v in (pulse.kick, pulse.middle, pulse.high)])
        self.hits = np.minimum(1.3, self.hits)
        self.level = self.means(pulse.loudness)
        self.color = self.means(pulse.bands)
        self.power = self.means(pulse.flux)
        self.sound = np.array([pulse.loudness[a:b].max(initial=0)
                               for a,b in zip(self.ends, self.ends[1:])])
        self.busy = (.28*scale(self.level,.11) + .27*scale(self.power,.07)
                     + .25*scale(self.hits[2].mean(1),.12)
                     + .20*scale(self.hits[1,:,1::2].mean(1),.10))
        self.busy[self.sound < .06] = 0
        # 段落边界同时看音色、音量、节奏型改变。前后各比较两小节。
        tone = self.color-self.color.mean(axis=1,keepdims=True)
        self.features = np.column_stack([tone, self.level, self.power, self.hits.mean(axis=2).T])
        self.features = (self.features-self.features.mean(axis=0))/np.maximum(
            self.features.std(axis=0), .06)
        points = [np.linalg.norm(self.features[max(0,i-2):i].mean(0)
                                 - self.features[i:i+2].mean(0)) for i in range(1,self.count)]
        self.edge = np.r_[1., scale(np.asarray(points),1.) if points else [], 1.]
        self.silent = (self.sound < .046) | ((self.level < .007) & (self.power < .02))
        self.last = int(np.flatnonzero(~self.silent)[-1]+1) if (~self.silent).any() else 0
        self.safety = pulse.duration-.015

    def means(self, data):
        return np.array([data[a:b].mean(axis=0) if b>a else np.zeros(data.shape[1:])
                         for a,b in zip(self.ends, self.ends[1:])])

    def time(self, index):
        k = int(index)
        return float(self.times[k] + (index-k)*(self.times[k+1]-self.times[k]))

    def changes(self, a, b):
        return any(a < t < b for t in self.clock)



# 起止为白谱中从零开始的小节编号，区间右端不含。一个候选是一套完整动作。
# 只保存切点与用途，键位、同押、等待和速度细分均从白谱读取。
PHRASES = {
    8: [
        (2, "开场双押与双 S"), (10, "弧线接转圈"), (18, "连续拍划"),
        (26, "拍划接纵连双押"), (34, "换手折线"), (50, "留白大弧线"),
        (58, "交替点按接长押"), (66, "错位绕圈"), (74, "绕圈接短押"),
        (93, "长弧线问答"), (95, "长弧接守键"), (101, "守键接扫键"),
        (109, "交替直线"), (117, "反向直线与双绕圈"),
    ],
    4: [
        (2, "开场双押"), (6, "对称双 S"), (10, "交替弧线"), (14, "弧线接扫键"),
        (18, "直线复拍"), (22, "复拍接扇形"), (26, "反向复拍"), (30, "双押接扇形"),
        (34, "换手折线"), (38, "对称折线"), (42, "错位长押"),
        (50, "大弧线"), (54, "反向大弧线"), (58, "短交替与长押"), (62, "切分双押"),
        (66, "绕圈问答"), (70, "绕圈停顿"), (74, "反向绕圈"), (95, "长轨问答"),
        (99, "单手守键"), (97, "绕圈接守键"), (109, "直线接双划"),
        (113, "反拍直线"), (117, "反向双划"), (121, "双绕圈"),
    ],
    2: [
        (2, "双押与长押"), (8, "双 S"), (10, "回转"), (18, "拍划"),
        (28, "直线复拍"), (30, "纵连双押"), (32, "双押接扇形"), (36, "折线"),
        (40, "双 V"), (42, "错位长押"), (50, "长弧线"), (58, "点按接双押"),
        (62, "切分拍划"), (64, "后拍双押"), (66, "绕圈"), (72, "单点收句"),
        (95, "大环"), (99, "守键"), (109, "交替直线"), (111, "对称星"),
        (119, "反向对称星"), (137, "收束扇形"),
    ],
    1: [
        (2, "开场单句"), (10, "弧线"), (33, "短扇形"), (31, "双押拍划"),
        (40, "双 V"), (49, "双长押"), (58, "短交替"), (62, "切分"),
        (64, "后拍双押"), (73, "单个绝赞"), (108, "双绝赞"), (139, "双押移位"),
    ],
}


@dataclass
class Block:
    start: int
    length: int
    name: str
    notes: Template
    trim: int
    attacks: np.ndarray
    density: np.ndarray

    @classmethod
    def build(cls, source, start, length, name, trim=0):
        notes = source.portion(start*BAR, (start+length)*BAR-trim)
        attacks = np.zeros((length, SLOTS))
        density = np.zeros(length)
        for tick, group in notes.heads.items():
            bar, sub = divmod(tick, BAR)
            for _, kind, *_ in group:
                value = 1.5 if kind in ("BST", "BRK") else 1.
                attacks[bar, min(SLOTS-1, round(sub*SLOTS/BAR))] += value
                density[bar] += 2 if kind in ("STR", "BST") else 1
        return cls(start, length, name, notes, trim, np.minimum(attacks, 3), density)

    @property
    def end(self):
        return self.start+self.length


@dataclass
class Use:
    at: int
    block: Block
    focus: str
    reason: str

    @property
    def until(self):
        return self.at+self.block.length


def library(source):
    pool = {size: [Block.build(source, start, size, name) for start, name in choices]
            for size, choices in PHRASES.items()}
    # 可独立删去句末的高速转圈，给下一句留下换手时间。
    for start, name in [(10,"交替弧线"), (74,"绕圈接短押")]:
        pool[8].append(Block.build(source, start, 8, name, 2*BEAT))
    return pool


def layer(music, begin, end):
    """整句选择同一组音头。低频跟鼓，中频跟主奏，高频跟切分。"""
    v = music.hits[:, begin:end]
    # 低频在明确的强拍上集中时，避免被高频密集装饰带跑。
    clarity = np.maximum(0., v[:, :, ::4].mean((1,2))-v[:, :, 1::2].mean((1,2)))
    spread = v.std((1,2))
    score = spread + np.array([.06,.10,.08])*clarity + np.array([0.,.062,.012])
    idx = int(np.argmax(score))
    return ("低频鼓点","中频旋律","高频切分")[idx], v[idx]


def correspondence(block, hits):
    mask = block.attacks
    avg = np.average(hits, weights=mask)
    return (avg-hits.mean()) / max(.12, hits.std())


def spotlight(music, source):
    """在有连续声响的强乐句放白谱招牌段，乐句太短时选短版。"""
    n = music.last
    for length, start, title in [
            (16, 125, "拍划、双押移位与转圈"), (12, 129, "双转圈与移位"),
            (8, 125, "拍划接转圈"),
            (4, 129, "直线接转圈"), (2, 137, "扇形收束")]:
        best = None
        block = Block.build(source, start, length, title)
        for a in range(n-length+1):
            b = a+length
            if music.time(a+block.notes.end_tick/BAR) > music.stop:
                continue
            if music.changes(a,b) or music.silent[a:b].any():
                continue
            energy = music.busy[a:b]
            # 保证整段有持续的声响，不能为了放长版把前后安静的小节一起吞进来。
            if energy.mean() < .26 or energy.reshape(-1,2).mean(1).min() < .23:
                continue
            focus, hits = layer(music, a, b)
            score = (2.4*energy.mean() + .6*energy[-min(2,length):].mean()
                     + .35*correspondence(block, hits)
                     + .28*(music.edge[a]+music.edge[b]) + .4*b/n
                     + .33*(a%8 == 0) + .15*(a%4 == 0))
            if b < n:
                score += .5*max(energy[-2:].mean()-music.busy[b:b+2].mean(), 0.)
            if a == 0 and n >= length+8:
                score -= 1.2
            if best is None or score > best[0]:
                best = score, Use(a, block, focus, "强段引用")
        if best:
            return best[1]
    return None


def split(music, left, right):
    """动态规划找乐句边界。稳定的长句保留，音色突变和停顿允许提前换句。"""
    cost, parent = {left: 0.}, {}
    for b in range(left+1, right+1):
        for size, base in [(8, .76), (4, .75), (2, .93), (1, 1.12)]:
            a = b-size
            if a < left:
                continue
            edge = .50*music.edge[a] + .23*(a%8 == 0) + .07*(a%4 == 0)
            if size == 8:
                # 四小节内有强烈对比，切开可各自匹配。
                base += .56*abs(music.busy[a:a+4].mean()-music.busy[a+4:b].mean())
            value = cost[a] + base-edge
            if value < cost.get(b, math.inf):
                cost[b], parent[b] = value, a
    parts = []
    while right > left:
        parts.append((parent[right], right))
        right = parent[right]
    return parts[::-1]


def similarity(music, left, right, size):
    diff = music.features[left:left+size]-music.features[right:right+size]
    timing = music.hits[:, left:left+size]-music.hits[:, right:right+size]
    return float(np.mean(diff**2)+3*np.mean(timing**2))


def handoff(prev, at, block, bpm):
    if prev is None:
        return True
    old = prev.block
    if prev.until == at and old.end == block.start and not old.trim:
        return True
    gap = (at-prev.at)*BAR + min(block.notes.heads)-old.notes.end_tick
    if gap*60/(BEAT*bpm) < .105:
        return False
    # 一手划完立即反向大跳或同键叠判，宁可在这里换一组。
    t = min(block.notes.heads)
    keys = {v[0] for v in block.notes.heads[t]}
    for tick, group in old.notes.heads.items():
        for note in group:
            key, kind, *_ = note
            end = old.notes.end_of(tick, note)
            delay = ((at-prev.at)*BAR+t-end)*60/(BEAT*bpm)
            if delay >= .21:
                continue
            if (tick,key) in old.notes.slides:
                key = old.notes.slides[tick,key][-1]
                if key in keys and delay < .155:
                    return False
            elif key in keys and delay < .115:
                return False
    return True


def choose(music, pool, history, a, b, must_follow=None):
    size = b-a
    focus, hits = layer(music, a, b)
    target = music.busy[a:b]
    prev = history[-1] if history else None
    best = None
    for block in pool[size]:
        # 只选能完整结束的片段，不裁掉最后一颗星的尾巴。
        if music.time(a+block.notes.end_tick/BAR) > music.stop:
            continue
        if not handoff(prev, a, block, music.fastest):
            continue
        use = Use(a, block, focus, "按音头和强弱")
        if must_follow and not handoff(use, must_follow.at, must_follow.block, music.fastest):
            continue
        density = np.clip((block.density-1)/13, 0., 1.)
        cost = abs(target.mean()-density.mean())*3.4 + np.mean(abs(target-density))*.58
        gain = .43*correspondence(block, hits)-cost
        if block.start in (10,74) and size == 8:
            # 有声部支撑的快收才保留转圈。
            busy_end = target[-1] > .67 and hits[-1,8:].mean() > .42
            gain += .32 if busy_end != bool(block.trim) else -.32
        if b < music.last and block.end in (18,82) and not block.trim:
            # 若下一句没有合适的落点，优先采用删去结尾连转的短版。
            if block.end == 82 or music.busy[b:b+4].mean() < .59:
                gain -= .75
        if size == 8 and focus == "低频鼓点" and block.start in (18,26) and target.mean() > .47:
            gain += .99
        if a == 0 and block.start == 2:
            gain += 1.5
            use.reason = "开场"
        if b == music.last:
            gain += .22 * (block.end in (10,26,34,44,74,139))
        if prev and prev.until == a and prev.block.end == block.start:
            gain += .46
            use.reason = "承接原句"
        # 同一句重现时允许动作复现。其余位置优先换用未出现过的片段。
        repeat = 0.
        for old in history:
            overlap = min(block.end,old.block.end)-max(block.start,old.block.start)
            if overlap <= 0:
                continue
            if a-old.at <= 16:
                gain -= 1.9*overlap/size
            else:
                gain -= .40*overlap/size
                if size >= 4 and old.block.start == block.start and old.block.length == size:
                    distance = similarity(music, a, old.at, size)
                    repeat = max(repeat, 1.5*(1-distance/.50))
        if repeat > .50:
            use.reason = "同句呼应"
        gain += repeat
        if best is None or gain > best[0]:
            best = gain, use
    return best[1] if best else None



def accents(music, source):
    """保留位置合适的整段引用，停顿和尾奏按真实声响处理。"""
    peak = spotlight(music, source)
    locked = {}
    if peak:
        locked[peak.at] = peak
    n = music.last

    def add(at, start, size, label, reason, trim=0):
        if at < 0 or at+size > n or music.changes(at,at+size):
            return
        if any(used.at < at+size and at < used.until for used in locked.values()):
            return
        block = Block.build(source, start, size, label, trim)
        if start == 81 and music.silent[at+5]:
            # 白谱长等待中间的单颗绝赞只在有声音时保留，星头和滑轨始终成套。
            t = 5*BAR+BEAT
            if block.notes.heads.get(t) == [(5, "BRK")]:
                block.notes.heads.pop(t)
                block.notes.total -= 1
        if music.time(at + block.notes.end_tick/BAR) > music.stop:
            return
        if any((used.until == at and not handoff(used, at, block, music.fastest)) or
               (used.at == at+size and not handoff(Use(at,block,"",""),used.at,used.block,music.fastest))
               for used in locked.values()):
            return
        locked[at] = Use(at, block, layer(music, at, at+size)[0], reason)

    # 32 拍延迟星横跨整个间歇，只有前段密集、中央安静、随后重入时才整组保留。
    gaps = []
    for a in range(n-11):
        before = music.level[a:a+3].mean()
        middle = music.level[a+3:a+10].mean()
        after = music.level[a+10:a+12].mean()
        if min(before,after) > .07 and middle < .43*min(before,after):
            gaps.append((before+after-2*middle, a))
    if gaps:
        add(max(gaps)[1],81,12,"转圈接 32 拍延迟星","停顿后重入")

    # 原曲本身有足够长的安静尾声，才容纳 12 拍等待的扇形。
    if n >= 4 and music.level[-4] > .10 and music.level[-3:-1].mean() < music.level[-4]*.42:
        add(n-4,145,4,"延迟扇形","长尾声")

    if peak and peak.block.end == 141 and peak.until < n:
        at = peak.until
        if (at+4 <= n and music.busy[at:at+4].mean() > .70 and
                music.hits[2,at:at+4,1::2].mean() > .30 and music.fastest <= 285):
            add(at,141,4,"交替连打与扫键","高速尾句")
        # 若急停，仅保留原谱下一拍的落点，其余连打省略。
        if at not in locked:
            add(at,141,1,"转圈落点","句末换气",BAR-BEAT//4)
    # 弱尾音有连续的短促音头，取原来的交替句，舍去后面的双长押。
    if n >= 2 and n-1 not in locked and music.busy[n-1] < .25:
        hits = music.hits[1,n-1]
        if np.count_nonzero(hits[::2] > .28) >= 4:
            add(n-1,58,1,"短交替","尾部短音")
    return locked


def plan(music, source):
    pool = library(source)
    locked = accents(music, source)
    uses = []

    def fill(a, b, after):
        choice = choose(music, pool, uses, a, b, after)
        if choice:
            uses.append(choice)
        elif b-a > 1:
            middle = (a+b)//2
            fill(a, middle, None)
            fill(middle, b, after)

    i = 0
    while i < music.last:
        if i in locked:
            uses.append(locked[i])
            i = locked[i].until
            continue
        if music.silent[i]:
            i += 1
            continue
        end = i+1
        while end < music.last and not music.silent[end] and end not in locked and end not in music.clock:
            end += 1
        for a,b in split(music,i,end):
            fill(a,b,locked.get(b))
        i = end
    return uses


def assemble(music, uses, offset):
    lead = round((music.anchor-offset)*BAR/music.bar)
    heads, slides = {}, {}
    for use in uses:
        base = lead+use.at*BAR
        for t, group in use.block.notes.heads.items():
            if base+t in heads:
                raise ValueError("两个片段的起音冲突")
            heads[base+t] = group
        for (t,k), track in use.block.notes.slides.items():
            slides[base+t,k] = track
    if not heads:
        raise ValueError("有效声音不足以放下一组配置，请检查首拍")
    clock = {0: music.bpm}
    clock.update({lead+k*BAR:v for k,v in music.clock.items() if k and lead+k*BAR<=max(heads)})
    result = Template(heads, slides, clock, sum(map(len,heads.values()))+len(slides))
    if offset + seconds(clock, 0, result.end_tick) > music.safety + .001:
        raise ValueError("有音符超出原曲，已停止")
    return result
