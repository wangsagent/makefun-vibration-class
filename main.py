"""Vibration trend classification and onset estimation (stdlib only).

Approach: work in log10 amplitude space. Split off the low inactive-floor
cluster (largest log-gap below the upper quartile, guarded by absolute
floor level), drop isolated glitches, then detect changes on robust
time-binned medians: a spike is a brief elevation that recovers to the
pre-spike baseline; otherwise the best two-level split gives a step or,
if the level is still rising at the end, a sustained rise. Onset is the
first sustained departure from the pre-change level, refined on raw
readings near the fitted change point. Rules A/B/C gate insufficient_data.
"""
import json
import math
import os
from statistics import median

CHANGE_MIN = 0.07   # smallest level shift (dex) treated as a real change
SPIKE_MIN = 0.15    # smallest peak elevation (dex) treated as a spike
RECOVER_MAX = 0.15  # post-spike level must return within this of baseline


def wmean(vals, ws):
    return sum(v * w for v, w in zip(vals, ws)) / max(1e-12, sum(ws))


def med(vals):
    return median(vals) if vals else 0.0


# ---------------- active / inactive split ----------------
def active_mask(y):
    """True where the reading is active. Low floor readings form a cluster
    separated by a clear log-gap from the active level; a handful of low
    readings are glitches, not floor, and stay active."""
    n = len(y)
    ys = sorted(y)
    q75 = ys[min(n - 1, (3 * n) // 4)]
    best = None
    for j in range(n - 1):
        if ys[j + 1] > q75:
            break
        g = ys[j + 1] - ys[j]
        if best is None or g > best[0]:
            best = (g, j)
    if best and best[0] >= 0.15:
        j = best[1]
        lo, hi = ys[:j + 1], ys[j + 1:]
        if med(lo) <= -0.85 and med(hi) - med(lo) >= 0.6:
            thr = ys[j + 1]
            low = [v < thr for v in y]
            if sum(low) <= 3 and sum(low) <= 0.05 * n:
                return [True] * n  # isolated glitches, not a floor
            return [not v for v in low]
    return [True] * n


# ---------------- de-glitch (fitting only) ----------------
def good_mask(t, y, act):
    """Drop isolated outliers: neighbours on both sides agree with each
    other but not with this reading. Returns mask over active readings."""
    idx = [i for i, a in enumerate(act) if a]
    m = len(idx)
    if m < 7:
        return [a for a in act]
    # local noise scale from neighbour deviations
    devs = []
    for k in range(m):
        i = idx[k]
        nb = [y[idx[j]] for j in range(max(0, k - 3), min(m, k + 4)) if j != k]
        devs.append(abs(y[i] - med(nb)))
    sig = 1.4826 * med(devs)
    thr = max(0.45, 5.0 * sig)
    good = [a for a in act]
    for k in range(m):
        i = idx[k]
        before = [y[idx[j]] for j in range(max(0, k - 3), k)]
        after = [y[idx[j]] for j in range(k + 1, min(m, k + 4))]
        if not before or not after:
            continue
        a, b = med(before), med(after)
        if abs(a - b) < 0.15 and abs(y[i] - 0.5 * (a + b)) > thr:
            good[i] = False
    return good


# ---------------- binning ----------------
def make_bins(t, y):
    n = len(t)
    if n == 0:
        return []
    nb = min(60, max(12, n // 4))
    t0, t1 = t[0], t[-1]
    span = max(1e-9, t1 - t0)
    buckets = [[] for _ in range(nb)]
    for ti, yi in zip(t, y):
        k = min(nb - 1, int((ti - t0) / span * nb))
        buckets[k].append((ti, yi))
    out = []
    for b in buckets:
        if not b:
            continue
        out.append((med([x[0] for x in b]), med([x[1] for x in b]),
                    len(b), b[0][0], b[-1][0]))
    return out  # (center, level, count, tmin, tmax)


def step_fit(bins):
    """Best two-level split on binned medians. Returns (j, L0, L1, sse)."""
    B = len(bins)
    if B < 4:
        return None
    cs = [b[0] for b in bins]
    ms = [b[1] for b in bins]
    ws = [float(b[2]) for b in bins]
    best = None
    for j in range(2, B - 1):
        w0, w1 = sum(ws[:j]), sum(ws[j:])
        if w0 < 3 or w1 < 3:
            continue
        l0 = wmean(ms[:j], ws[:j])
        l1 = wmean(ms[j:], ws[j:])
        sse = sum(w * (m - l0) ** 2 for m, w in zip(ms[:j], ws[:j]))
        sse += sum(w * (m - l1) ** 2 for m, w in zip(ms[j:], ws[j:]))
        if best is None or sse < best[3]:
            best = (j, l0, l1, sse)
    return best


def rise_fit(bins):
    """Best flat-then-linear split on bins. Returns (j, L0, slope, sse)."""
    B = len(bins)
    if B < 5:
        return None
    cs = [b[0] for b in bins]
    ms = [b[1] for b in bins]
    ws = [float(b[2]) for b in bins]
    best = None
    for j in range(2, B - 2):
        w0 = sum(ws[:j])
        if w0 < 3:
            continue
        l0 = wmean(ms[:j], ws[:j])
        sse = sum(w * (m - l0) ** 2 for m, w in zip(ms[:j], ws[:j]))
        # linear regression on bins >= j (weighted)
        sw = sum(ws[j:])
        sx = sum(w * c for w, c in zip(ws[j:], cs[j:]))
        sy = sum(w * m for w, m in zip(ws[j:], ms[j:]))
        sxx = sum(w * c * c for w, c in zip(ws[j:], cs[j:]))
        sxy = sum(w * c * m for w, c, m in zip(ws[j:], cs[j:], ms[j:]))
        den = sw * sxx - sx * sx
        if abs(den) < 1e-12:
            continue
        sl = (sw * sxy - sx * sy) / den
        ic = (sy - sl * sx) / sw
        sse += sum(w * (m - (ic + sl * c)) ** 2
                   for w, c, m in zip(ws[j:], cs[j:], ms[j:]))
        if sl > 0 and (best is None or sse < best[4]):
            best = (j, l0, sl, ic, sse)
    return best


# ---------------- spike detection ----------------
def spike_detect(bins, tg, yg):
    """A run of bins clearly above the pre-run baseline that later returns
    to it. Returns (onset_bin, L0, peak) or None."""
    B = len(bins)
    if B < 6:
        return None
    medall = med([b[1] for b in bins])
    above = [b[1] > medall + 0.10 for b in bins]
    i = 0
    while i < B:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < B and above[j + 1]:
            j += 1
        # run bins i..j
        if i >= 2 and j + 1 < B:
            pre = med([b[1] for b in bins[:i]])
            post = med([b[1] for b in bins[j + 1:]])
            peak = max(b[1] for b in bins[i:j + 1])
            if peak - pre >= SPIKE_MIN and post - pre <= RECOVER_MAX:
                tlo, thi = bins[i][3], bins[j][4]
                el = [(tt, yy) for tt, yy in zip(tg, yg)
                      if tlo <= tt <= thi and yy > pre + 0.12]
                if len(el) >= 3 and el[-1][0] - el[0][0] >= 2.0:
                    return (i, pre, peak)
        i = j + 1
    return None


# ---------------- onset refinement ----------------
def first_crossing(tg, yg, l0, thr, tlo, thi):
    """First time the median-smoothed series stays above thr near [tlo,thi].
    Requires a below-threshold value earlier in the window, so a series
    already elevated at the window start does not fake a crossing.
    Returns midpoint of the bracketing raw readings, or None."""
    n = len(tg)
    seen_below = False
    for k in range(n):
        if tg[k] < tlo:
            continue
        if tg[k] > thi:
            break
        if k + 2 >= n:
            break
        m1 = med(yg[k:k + 3])
        if m1 <= thr:
            seen_below = True
            continue
        if not seen_below:
            continue
        w2 = yg[k + 3:k + 6]
        if not w2 or med(w2) > thr:
            return 0.5 * (tg[k - 1] + tg[k]) if k > 0 else tg[k]
    return None


def value_grid_onset(tg, yg, tau_hi):
    """Grid search for a flat-then-linear-in-value break. Best for rises
    linear in amplitude; biased late for accelerating rises, so it is
    averaged with the threshold crossing. Subsampled for speed."""
    n = len(tg)
    if n < 12:
        return None
    step = max(1, n // 400)
    W = [(tg[i], 10.0 ** yg[i]) for i in range(0, n, step)
         if tg[i] <= tau_hi + 10.0]
    if len(W) < 12:
        return None
    best = None
    tau = tg[0] + 8.0
    gstep = max(0.5, (tau_hi - tg[0]) / 150.0)
    while tau <= tau_hi:
        pre = [vv for tt, vv in W if tt < tau]
        post = [(tt, vv) for tt, vv in W if tt >= tau]
        if len(pre) >= 4 and len(post) >= 5:
            l0 = sum(pre) / len(pre)
            m2 = len(post)
            sx = sum(p[0] for p in post)
            sy = sum(p[1] for p in post)
            sxx = sum(p[0] * p[0] for p in post)
            sxy = sum(p[0] * p[1] for p in post)
            den = m2 * sxx - sx * sx
            if abs(den) > 1e-12:
                sl = (m2 * sxy - sx * sy) / den
                ic = (sy - sl * sx) / m2
                if sl > 0:
                    sse = sum((vv - l0) ** 2 for tt, vv in W if tt < tau)
                    sse += sum((vv - (ic + sl * tt)) ** 2
                               for tt, vv in post)
                    if best is None or sse < best[1]:
                        best = (tau, sse)
        tau += gstep
    return best[0] if best else None


def noise_sigma(tg, yg):
    """Robust noise scale from adjacent readings close in time."""
    diffs = []
    for i in range(1, len(tg)):
        if tg[i] - tg[i - 1] <= 2.0:
            diffs.append(abs(yg[i] - yg[i - 1]))
    if len(diffs) < 5:
        return 0.03
    return max(0.01, 1.4826 * med(diffs) / 1.4142)


# ---------------- classification ----------------
def classify(t, y, _depth=0):
    """t, y: full series (log values). Returns (label, onset)."""
    n = len(t)
    act = active_mask(y)
    ta = [t[i] for i in range(n) if act[i]]
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    good = good_mask(t, y, act)
    tg = [t[i] for i in range(n) if good[i]]
    yg = [y[i] for i in range(n) if good[i]]
    bins = make_bins(tg, yg)
    if len(bins) < 4:
        return "no_change", None

    def confirm(tau, depth):
        """Confirmation counts around tau; returns label or None."""
        pre = [tt for tt in ta if tt < tau]
        post = [tt for tt in ta if tt >= tau]
        if len(pre) < 6 or (pre and pre[-1] - ta[0] < 10.0):
            return "insufficient_data"
        if len(post) < 7 or (post and ta[-1] - post[0] < 14.0):
            return "insufficient_data"
        return None

    # --- spike first: brief elevation with recovery ---
    sp = spike_detect(bins, tg, yg)
    if sp:
        bi, l0, peak = sp
        tlo = bins[bi][3]
        pre_sp = [yy for tt, yy in zip(tg, yg) if tt < tlo - 5.0]
        sigp = noise_sigma([tt for tt in tg if tt < tlo - 5.0], pre_sp) \
            if len(pre_sp) >= 5 else noise_sigma(tg, yg)
        thr = l0 + min(0.8 * (peak - l0),
                       max(0.5 * (peak - l0), 2.5 * sigp))
        tau = first_crossing(tg, yg, l0, thr, tlo - 10.0, tlo + 10.0)
        if tau is None:
            tau = tlo
        # return-to-earlier-regime guard
        start = med(yg[:5])
        if abs(peak - start) <= 0.10 and l0 < peak - 0.15:
            return "no_change", None
        bad = confirm(tau, 0)
        if bad:
            return _earlier_or_bad(t, y, tau, ta, bad, _depth)
        return "spike_recovery", tau

    # --- step / rise via best two-level split ---
    st = step_fit(bins)
    if st is None:
        return "no_change", None
    j, l0, l1, sse = st
    if l1 - l0 < CHANGE_MIN:
        return "no_change", None
    # significance: residual spread of bins vs the jump
    resid = []
    for k, b in enumerate(bins):
        resid.append(b[1] - (l0 if k < j else l1))
    sig = max(0.005, 1.4826 * med([abs(r) for r in resid]))
    w0 = sum(b[2] for b in bins[:j])
    w1 = sum(b[2] for b in bins[j:])
    se = sig * math.sqrt(1.0 / w0 + 1.0 / w1)
    if (l1 - l0) / max(se, 1e-9) < 4.0 and l1 - l0 < 0.12:
        return "no_change", None
    # still rising at the end? compare within the post-onset segment only
    post = bins[j:]
    rising = False
    if len(post) >= 4:
        half = len(post) // 2
        if med([b[1] for b in post[-max(1, len(post) // 4):]]) - \
           med([b[1] for b in post[:half]]) >= 0.05:
            rising = True
    rf = rise_fit(bins)
    if rf and rf[4] < 0.7 * sse and l1 - l0 >= 0.15:
        rising = True
    tau_mid = 0.5 * (bins[j - 1][4] + bins[j][3])
    if rising:
        if rf:
            l0r, tau_c = rf[1], bins[rf[0]][3]
        else:
            cut = tg[0] + 0.25 * (tg[-1] - tg[0])
            l0r = med([yy for tt, yy in zip(tg, yg) if tt <= cut])
            tau_c = tau_mid
        pre25 = [yy for tt, yy in zip(tg, yg)
                 if tt <= tg[0] + 0.25 * (tg[-1] - tg[0])]
        if len(pre25) >= 4:
            m25 = med(pre25)
            sigp = max(0.01, 1.4826 * med([abs(v - m25) for v in pre25]))
        else:
            sigp = 0.03
        t_cross = first_crossing(tg, yg, l0r,
                                 l0r + max(0.05, 2.5 * sigp),
                                 tau_c - 15.0, tau_c + 15.0)
        t_val = value_grid_onset(tg, yg, tau_mid)
        cands = [c for c in (t_cross, t_val) if c is not None]
        tau = sum(cands) / len(cands) if cands else tau_c
        tau = min(max(tau, tau_c - 15.0), tau_c + 15.0)
        label = "sustained_rise"
    else:
        pre_st = [yy for tt, yy in zip(tg, yg) if tt < tau_mid - 5.0]
        sigp = noise_sigma([tt for tt in tg if tt < tau_mid - 5.0],
                           pre_st) if len(pre_st) >= 5 \
            else noise_sigma(tg, yg)
        thr = l0 + min(0.8 * (l1 - l0),
                       max(0.5 * (l1 - l0), 2.5 * sigp))
        tau = first_crossing(tg, yg, l0, thr, tau_mid - 10.0,
                             tau_mid + 10.0)
        if tau is None:
            tau = tau_mid
        label = "step_stable"
    # return-to-earlier-regime guard
    start = med(yg[:5])
    late = med(yg[-max(3, len(yg) // 5):])
    if abs(late - start) <= 0.08 and l0 < late - 0.12:
        return "no_change", None
    bad = confirm(tau, 0)
    if bad:
        return _earlier_or_bad(t, y, tau, ta, bad, _depth)
    return label, tau


def _earlier_or_bad(t, y, tau, ta, bad, depth):
    """A tail departure that is not a confirmed change: look for an
    earlier confirmed change in the series truncated before it."""
    if depth > 0:
        return bad, None
    pre_t = [tt for tt in ta if tt < tau]
    if not pre_t:
        return bad, None
    cut = pre_t[-1]
    ti = [k for k in range(len(t)) if t[k] <= cut]
    if len(ti) < 20:
        return bad, None
    lab2, tau2 = classify([t[k] for k in ti], [y[k] for k in ti], depth + 1)
    if lab2 in ("step_stable", "sustained_rise", "spike_recovery"):
        return lab2, tau2
    return bad, None


# ---------------- io ----------------
def solve_one(data):
    t = [float(v) for v in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    y = [math.log10(max(x, 1e-12)) for x in v]
    label, tau = classify(t, y)
    if tau is None:
        return {"label": label, "onset_time": None}
    tau = min(max(tau, t[0]), t[-1])
    return {"label": label, "onset_time": round(float(tau), 4)}


def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(odir, exist_ok=True)
    for name in sorted(os.listdir(idir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(idir, name), encoding="utf-8") as f:
            data = json.load(f)
        try:
            out = solve_one(data)
        except Exception:
            out = {"label": "no_change", "onset_time": None}
        stem = name[:-3]
        with open(os.path.join(odir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
