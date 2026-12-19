"""估计歌曲拍速、起拍、分频音头和音色变化，所有时间都基于原音轨。"""
from dataclasses import dataclass, replace
import math
import numpy as np

RATE = 12000
FPS = 200


def _normalise(a):
    scale = np.percentile(a, 99.5)
    return np.minimum(a / max(float(scale), float(a.max()) * .01, 1e-8), 2.0)


def accents(samples):
    """返回每 5 毫秒的音头强度、低频音头和整体响度。"""
    step = RATE // FPS
    size = 512
    win = np.hanning(size).astype("f")
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, size // 2), size)[::step]
    strength = np.zeros(len(frames))
    low = np.zeros_like(strength)
    rms = np.zeros_like(strength)
    middle = np.zeros_like(strength)
    high = np.zeros_like(strength)
    bands = np.empty((len(frames), 9))
    edges = [1, 4, 7, 13, 22, 40, 68, 105, 165, 240]
    for i in range(0, len(frames), 4000):
        a, b = max(i - 4, 0), min(i + 4000, len(frames))
        mag = np.abs(np.fft.rfft(frames[a:b] * win, axis=1))
        rms[i:b] = np.linalg.norm(mag[i-a:], axis=1)
        for k, (lo, hi) in enumerate(zip(edges, edges[1:])):
            bands[i:b, k] = np.log1p(np.linalg.norm(mag[i-a:, lo:hi], axis=1))
        mag = np.log1p(mag * 2.5)
        delta = np.maximum(mag[4:] - mag[:-4], 0)
        strength[a+4:b] = np.linalg.norm(delta[:, 2:220], axis=1)
        low[a+4:b] = np.linalg.norm(delta[:, 2:9], axis=1)
        middle[a+4:b] = np.linalg.norm(delta[:, 9:83], axis=1)
        high[a+4:b] = np.linalg.norm(delta[:, 83:230], axis=1)
    def peak(v):
        v = np.maximum(0., v - .70 * np.convolve(v, np.ones(21) / 21, "same"))
        return _normalise(np.convolve(v, [.15, .25, .35, .25], "same"))
    return peak(strength), peak(low), _normalise(rms), peak(middle), peak(high), bands


def _period(flux, kick):
    """相关性选拍长，傅里叶峰细化小数拍速。"""
    bpm = np.arange(72., 180., .01)
    freq = bpm / 60
    n = 1 << (len(flux) * 8 - 1).bit_length()
    score = np.zeros_like(bpm)
    ac_main = np.zeros_like(bpm)
    for v, gain in ((flux, .72), (kick, .28)):
        spec = np.fft.rfft(v-v.mean(), n)
        amp = abs(spec)
        ac = np.fft.irfft(amp**2, n)[:min(len(v), 10 * FPS)]
        ac = ac / max(ac[0], 1e-9)
        ac_main += gain * np.interp(FPS / freq, np.arange(len(ac)), ac)
        for m, weight in [(1, .38), (2, .25), (3, .12), (4, .15), (8, .1)]:
            score += gain * weight * np.interp(FPS*m/freq, np.arange(len(ac)), ac)
        bins = np.arange(min(len(amp), int(12*n/FPS)+2))
        band = amp[:len(bins)] / max(v.sum(), 1.e-8)
        for m, weight in [(1, .32), (2, .32), (4, .15)]:
            score += gain * weight * np.interp(freq*m*n/FPS, bins, band)
    i = int(np.argmax(score))
    return float(bpm[i]), float(ac_main[i])


def _grid(values, period):
    bins = max(24, round(period * FPS))
    phases = np.arange(len(values)) / (period * FPS)
    hist = np.bincount(np.rint((phases % 1) * bins).astype(int) % bins,
                       weights=values, minlength=bins)
    smooth = sum(np.roll(hist, n) * (5-abs(n)) for n in range(-4,5))
    peak = np.argmax(smooth)
    return peak * period / bins


def _refine(v, bpm, locked):
    period = 60 / bpm
    phase = _grid(v, period)
    # 用全段音头对齐直线，避免仅按开头几个鼓点测拍造成长歌漂移。
    for _ in range(2):
        grid = np.arange(phase, len(v)/FPS, period)
        if len(grid) < 4:
            break
        indices = np.rint(grid*FPS).astype(int)
        around = indices[:,None] + np.arange(-10,11)
        near = v[np.clip(around, 0, len(v)-1)]
        w = near.max(axis=1)
        hit = (indices + np.argmax(near, axis=1) - 10) / FPS
        good = (w > max(.18, np.percentile(w, 30))) & (abs(hit-grid)<.046)
        if good.sum()<4:
            break
        if not locked and good.sum()>8:
            delta = np.polyfit(np.where(good)[0], (hit-grid)[good], 1, w=w[good])[0]
            if abs(delta) < period * .006:
                period += delta
        phase = np.median(hit[good] - period*np.where(good)[0])
    result = 60/period
    if not locked:
        nearest = round(result*2)/2
        if abs(nearest-result)*len(v)/FPS/result < .029:
            result = nearest
        result = round(result, 4)
    period = 60/result
    # 正向差分的峰值通常比声源晚约 10ms。
    phase = (_grid(v, period) - .010) % period
    if phase >= period-.012 or phase < .004:
        phase = 0.
    return result, float(phase)

@dataclass(frozen=True)
class Pulse:
    bpm: float
    phase: float
    duration: float
    confidence: float
    flux: np.ndarray
    loudness: np.ndarray
    start: float
    finish: float
    kick: np.ndarray
    middle: np.ndarray
    high: np.ndarray
    bands: np.ndarray


def analyse(samples, bpm=None):
    if len(samples) < RATE:
        raise ValueError("不足 1 秒，无法可靠建立节拍")
    peak = float(np.max(np.abs(samples)))
    if not math.isfinite(peak) or peak < 1.e-6:
        raise ValueError("音频无可用声音，请检查选中的音轨")
    level, kick, rms, middle, high, bands = accents(samples / peak)
    detected, score = _period(level, kick)
    combined = level + kick * .45
    result, phase = _refine(combined, bpm or detected, bpm is not None)
    audible = np.flatnonzero(rms > .08)
    if not len(audible):
        raise ValueError("没有找到有效音乐段落")
    return Pulse(result, phase, len(samples)/RATE, score, combined, rms,
                 float(audible[0]/FPS), float(audible[-1]/FPS), kick, middle, high, bands)


def chart_speed(bpm):
    # 仅用二的整数次倍速。让拍点落在原音乐节拍或它的等分上。
    options = [bpm * 2**i for i in range(-4, 5) if 150 <= bpm * 2**i <= 320]
    return min(options, key=lambda x: abs(x-257))


def peaks(v, times):
    frame = np.rint(np.asarray(times) * FPS).astype(int)
    window = frame[..., None] + np.arange(-5, 9)
    inside = (window >= 0) & (window < len(v))
    return (v[window.clip(0, len(v)-1)] * inside).max(axis=-1)


def downbeat(pulse, hint=None, first=None):
    """复用已对齐的曲包偏移，否则在开头一小节内找强拍。"""
    beat = 60 / pulse.bpm
    if first is not None:
        if first >= pulse.finish:
            raise ValueError("首音超出歌曲有效范围，请检查 --first")
        return first, first
    lead = min(.90, pulse.finish*.10) if pulse.finish >= 6 else 0.
    earliest = max(lead, pulse.start-.095)
    if hint is not None and hint <= pulse.start + 4*beat:
        error = abs(math.remainder(hint-pulse.phase, beat))
        if error < min(.042, beat*.15):
            anchor = hint + max(0, math.ceil((earliest-hint)/(4*beat))) * 4*beat
            if anchor < pulse.finish:
                return hint, anchor
    beats = np.arange(pulse.phase, pulse.finish, beat)
    if not len(beats):
        return pulse.start, pulse.start
    flux = peaks(pulse.flux, beats)
    first = min(int(np.searchsorted(beats, max(0., pulse.start-.095))), len(beats)-1)
    opts = np.arange(first, min(first+4, len(beats)))
    accent = [np.mean(flux[k%4::4]) for k in opts]
    scores = flux[opts]*.68 + np.array(accent)*.55 - .115*(opts-first)
    initial = float(beats[opts[int(np.argmax(scores))]])
    if initial < lead and initial + beat*4 < pulse.finish - 1:
        initial += beat*4
    return initial, initial

def stable_tempos(pulse):
    """仅连续三个窗口都确认的新速度才构成候选区间，折叠半速与倍速。"""
    groups = []
    for t in range(int(pulse.start), int(pulse.finish)-11, 6):
        sl = slice(t*FPS, (t+12)*FPS)
        kick = pulse.kick[sl]
        bpm, corr = _period(pulse.flux[sl]-.45*kick, kick)
        if corr < .28:
            continue
        if groups and t-groups[-1][-1][0] <= 12:
            prev = groups[-1][-1][1]
            aligned = min([bpm/2, bpm, bpm*2], key=lambda v: abs(v-prev))
            if abs(aligned-prev) < prev*.01:
                groups[-1].append((t, aligned))
                continue
        groups.append([(t,bpm)])
    sections = []
    for window in groups:
        if len(window) < 3:
            continue
        left, right = window[0][0]+2, window[-1][0]+10
        sl = slice(left*FPS, right*FPS)
        kick = pulse.kick[sl]
        bpm, _ = _period(pulse.flux[sl]-.45*kick, kick)
        bpm, phase = _refine(pulse.flux[sl],bpm,False)
        bpm = float(bpm)
        if sections and abs(math.remainder(math.log2(bpm/sections[-1][2]), 1.)) < .045:
            sections[-1][1] = right
        else:
            sections.append([left, right, bpm, left+phase])
    return sections


def grid(pulse, hint=None, first=None, chart_bpm=None, auto=True):
    """分段拟合拍线。手动指定拍速时锁速，疑似变速必须通过两侧音头复核。"""
    offset, anchor = downbeat(pulse,hint,first)
    fixed = {0: chart_bpm or chart_speed(pulse.bpm)}
    if not auto or chart_bpm or pulse.duration < 34:
        return offset, anchor, fixed
    parts = stable_tempos(pulse)
    if len(parts) < 2:
        return offset, anchor, fixed
    left, previous, base, phase = parts[0]
    if left > pulse.start+14 and abs(math.remainder(math.log2(base/pulse.bpm),1.)) > .045:
        return offset, anchor, fixed
    p = replace(pulse, bpm=base, phase=phase % (60/base))
    origin, head = downbeat(p, hint, first)
    pos, now = 0, head
    bpm = chart_speed(base)
    clock = {pos:bpm}

    def evidence(times, step):
        main = peaks(pulse.flux, times)
        side = peaks(pulse.flux, times+.5*step)
        return float(np.mean(main-.38*side))

    for start, end, local, stamp in parts[1:]:
        speed = chart_speed(local)
        if abs(math.remainder(math.log2(speed/bpm),1.)) < .045:
            previous = end
            continue
        old_step, step = 60/bpm, 60/speed
        # 分五处复核。只在一段切分中出现的三比二节拍不能改变整首歌的拍线。
        def support(probe, phase, hop):
            first = phase + math.ceil((probe-phase)/hop)*hop
            return evidence(np.arange(first,probe+4.5,hop),hop)

        wins = sum(support(t,stamp,step) > support(t,now,old_step)+.055
                   for t in np.linspace(start+.5,end-5,5))
        if wins < 4:
            continue
        middle = (previous+start)/2
        choices = []
        for beats in range(max(8, math.floor((previous-6-now)/old_step)),
                           math.ceil((start+6-now)/old_step)):
            t = now+beats*old_step
            shift = math.remainder(stamp-t,step)
            past = np.arange(1,17)
            future = np.arange(16)
            before = evidence(t-past*old_step,old_step) - evidence(t+shift-past*step,step)
            following = evidence(t+shift+future*step,step) - evidence(t+future*old_step,old_step)
            score = before+following - abs(shift)*1.3 - abs(t-middle)*.013
            choices.append((score,beats,t,shift))
        if not choices:
            continue
        _, beats, t, shift = max(choices)
        full, partial = divmod(beats,4)
        if abs(shift) < .015:
            shift = 0.
        # 半小节转段时仅让衔接小节吸收相位差，长押与滑轨不跨变速点。
        if partial or shift:
            if not partial:
                full, partial = full-1, 4
            span = partial*old_step + (4-partial)*step + shift
            clock[pos+full] = round(240/span,6)
            t = now+full*4*old_step+span
            full += 1
        pos += full
        # 稳定拍速之间若有较长过渡，用局部六秒窗口每两小节复测。
        if start-t > 7:
            estimate = bpm
            while t < start-1:
                middle = round(t+240/estimate)
                sl = slice((middle-3)*FPS, (middle+3)*FPS)
                k = pulse.kick[sl]
                local_bpm, strength = _period(pulse.flux[sl]-.45*k,k)
                v = chart_speed(local_bpm)
                if strength > .16 and abs(v-estimate) < .16*estimate:
                    estimate = round(v,2)
                span = 480/estimate
                if t+span >= start-1:
                    span += math.remainder(stamp-(t+span),step)
                clock[pos] = round(480/span,6)
                pos, t = pos+2, t+span
        clock[pos] = speed
        now, bpm, previous = t, speed, end
    clock = {i:v for (i,v),old in zip(clock.items(), [None,*clock.values()]) if v != old}
    if len(clock) == 1:
        return offset, anchor, fixed
    return origin, head, clock
