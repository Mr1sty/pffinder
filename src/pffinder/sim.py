"""Bar-by-bar intraday simulator (numba).

Entry modes: 0 = market (next open), 1 = stop order (fixed trigger),
2 = limit order (level follows the line, using the previous bar's value).

Conservative assumptions: the stop wins when stop and target fall in the same
bar, targets must trade through by one tick, limits by ``through`` price units,
and every position is closed on the day it was opened.
"""
import numpy as np
from numba import njit

MARKET, STOP, LIMIT = 0, 1, 2


@njit(cache=True)
def _levels(dr, e, si, i, slmode, slk, slL, slS, A, tpmode, tpk):
    if slmode == 1:  # signal-bar extreme -/+ k ATR
        sl = (slL[si] - slk * A[si]) if dr > 0 else (slS[si] + slk * A[si])
    else:  # k ATR from entry
        sl = e - dr * slk * A[si]
    if np.isnan(sl) or (e - sl) * dr <= 0:
        return False, 0.0, 0.0, False
    if tpmode == 0:
        return True, sl, 0.0, False
    dist = abs(e - sl) if tpmode == 1 else A[si]
    return True, sl, e + dr * tpk * dist, True


@njit(cache=True)
def simulate(O, H, L, C, A, tod, day, keep, sigL, sigS, emode, lvL, lvS, valid,
             slmode, slk, tpmode, tpk, hasex, exL, exS, trail,
             w0, w1, flat, maxday, maxloss, tick, pv, comm, through):
    """Return (entry_index, direction, pnl) arrays, one element per trade."""
    n = len(O)
    oi = np.empty(n, np.int64)
    od = np.empty(n, np.int8)
    ou = np.empty(n)
    m = 0
    inpos = False
    pend = False
    dr = pdr = pexp = psi = ei = nt = nl = 0
    e = sl = tp = best = lastc = 0.0
    hastp = False
    cur = -1
    for i in range(1, n):
        if not keep[i]:
            continue
        if day[i] != cur:
            if inpos:  # data ended before the flat time (half day, gap): exit at last close
                oi[m] = ei; od[m] = dr; ou[m] = dr * (lastc - dr * tick - e) * pv - comm
                m += 1
                inpos = False
            cur = day[i]
            nt = nl = 0
            pend = False
        lastc = C[i]
        nxt = i + 1 < n and day[i + 1] == cur and keep[i + 1]
        if inpos:
            px = np.nan
            if (dr > 0 and L[i] <= sl) or (dr < 0 and H[i] >= sl):
                px = (min(O[i], sl) - tick) if dr > 0 else (max(O[i], sl) + tick)
            elif hastp and ((dr > 0 and H[i] >= tp + tick) or (dr < 0 and L[i] <= tp - tick)):
                px = tp
            elif tod[i] >= flat:
                px = C[i] - dr * tick
            elif hasex and ((dr > 0 and exL[i]) or (dr < 0 and exS[i])):
                px = (O[i + 1] if nxt else C[i]) - dr * tick
            if not np.isnan(px):
                u = dr * (px - e) * pv - comm
                oi[m] = ei; od[m] = dr; ou[m] = u
                m += 1
                nt += 1
                if u < 0:
                    nl += 1
                inpos = False
            elif trail > 0:
                if dr > 0:
                    best = max(best, C[i]); sl = max(sl, best - trail * A[i])
                else:
                    best = min(best, C[i]); sl = min(sl, best + trail * A[i])
            continue
        if pend:
            if i > pexp or tod[i] >= w1:
                pend = False
            else:
                hit = False
                ee = 0.0
                if emode == STOP:
                    lv = lvL[psi] if pdr > 0 else lvS[psi]
                    if (pdr > 0 and H[i] >= lv) or (pdr < 0 and L[i] <= lv):
                        hit = True
                        ee = (max(O[i], lv) if pdr > 0 else min(O[i], lv)) + pdr * tick
                else:
                    lv = lvL[i - 1] if pdr > 0 else lvS[i - 1]
                    if (pdr > 0 and L[i] <= lv - through) or (pdr < 0 and H[i] >= lv + through):
                        hit = True
                        ee = min(O[i], lv) if pdr > 0 else max(O[i], lv)
                if hit:
                    pend = False
                    ok, s_, t_, ht = _levels(pdr, ee, psi, i, slmode, slk, L, H, A, tpmode, tpk)
                    if ok:
                        if (pdr > 0 and L[i] <= s_) or (pdr < 0 and H[i] >= s_):
                            oi[m] = i; od[m] = pdr
                            ou[m] = pdr * (s_ - pdr * tick - ee) * pv - comm
                            m += 1; nt += 1; nl += 1
                        else:
                            inpos = True
                            dr = pdr; e = ee; sl = s_; tp = t_; hastp = ht; best = ee; ei = i
                    continue
        if nt >= maxday or nl >= maxloss or tod[i] < w0 or tod[i] >= w1:
            continue
        s = 1 if sigL[i] else (-1 if sigS[i] else 0)
        if s == 0 or np.isnan(A[i]):
            continue
        if emode == MARKET:
            if not nxt:
                continue
            ee = O[i + 1] + s * tick
            ok, s_, t_, ht = _levels(s, ee, i, i + 1, slmode, slk, L, H, A, tpmode, tpk)
            if ok:
                inpos = True
                dr = s; e = ee; sl = s_; tp = t_; hastp = ht; best = ee; ei = i + 1
        else:
            pend = True
            pdr = s; pexp = i + valid; psi = i
    if inpos:
        oi[m] = ei; od[m] = dr; ou[m] = dr * (lastc - dr * tick - e) * pv - comm
        m += 1
    return oi[:m], od[:m], ou[:m]
