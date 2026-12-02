#!/usr/bin/env python3
"""
retime_frames.py — recover true D405 exposure times for the extracted cir1 frames.

Finding: /camera/color/image_raw header.stamp = host publish time, smoothed to ~76 ms
(13.1 Hz). The sensor really exposes on a 15 Hz grid (T = 66.7 ms) and drops ~1 in 8
frames. After stride-2 extraction each interval is 2 or 3 periods (133 / 200 ms), which
shows up as a perfectly bimodal visual-displacement ratio (1.0x / 1.5x) while the header
intervals differ by only ~3 ms.

Model: tau_k = t0 + n_k * T, n_k integer, dn_k = n_{k+1} - n_k in {1..4}.
Viterbi over n_k with cost
   visual  : ((s_k / base_k) - dn_k / 2)^2 / sigma_r^2      (only while moving)
   anchor  : (tau_k - stamp_k - c)^2 / sigma_a^2            (keeps the clock tied to stamps)
   prior   : -log P(dn)  (2 most common, then 3)
T is refined by a 1-D search. Output frame_times_cir1.npz (names, stamps, tau, n, dn).
"""
import argparse
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).parent


def viterbi(stamps, ratio, moving, T, sigma_r=0.08, sigma_a=0.045, win=4):
    N = len(stamps)
    rel = stamps - stamps[0]
    centre = np.round(rel / T).astype(int)
    states = np.arange(-win, win + 1)                     # n_k = centre_k + state
    prior = {1: 4.0, 2: 0.0, 3: 0.8, 4: 4.0}
    INF = 1e18
    cost = np.full((N, len(states)), INF)
    back = np.zeros((N, len(states)), dtype=int)
    anchor = lambda k, n: ((n * T - rel[k]) / sigma_a) ** 2
    for a, s in enumerate(states):
        cost[0, a] = anchor(0, centre[0] + s)
    for k in range(1, N):
        for b, sb in enumerate(states):
            nb = centre[k] + sb
            best, arg = INF, 0
            for a, sa in enumerate(states):
                if cost[k - 1, a] >= INF:
                    continue
                dn = nb - (centre[k - 1] + sa)
                if dn not in prior:
                    continue
                c = cost[k - 1, a] + prior[dn]
                if moving[k - 1] and np.isfinite(ratio[k - 1]):
                    c += ((ratio[k - 1] - dn / 2.0) / sigma_r) ** 2
                if c < best:
                    best, arg = c, a
            cost[k, b] = best + anchor(k, nb)
            back[k, b] = arg
    path = np.zeros(N, dtype=int)
    path[-1] = int(np.argmin(cost[-1]))
    for k in range(N - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    n = centre + states[path]
    return n, float(cost[-1].min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pnp", default=str(HERE / "pnp_cir1.npz"))
    ap.add_argument("--matches", default=str(HERE / "matches_cir1.npz"))
    ap.add_argument("--out", default=str(HERE / "frame_times_cir1.npz"))
    args = ap.parse_args()

    m = np.load(args.matches)
    stamps, names = m["stamps"], m["names"]
    p = np.load(args.pnp)
    g = (p["pair_j"] - p["pair_i"]) == 1
    S = np.full(len(stamps) - 1, np.nan)
    S[p["pair_i"][g]] = np.linalg.norm(p["tvec"][g], axis=1)
    W = sliding_window_view(np.pad(S, 7, constant_values=np.nan), 15)
    with np.errstate(all="ignore"):
        base = np.nanpercentile(W, 30, axis=1)
    ratio = S / base
    moving = np.isfinite(base) & (base > 4e-3)
    print(f"moving intervals: {moving.sum()}/{len(S)}")

    best = None
    for T in np.linspace(0.0664, 0.0670, 13):
        n, c = viterbi(stamps, ratio, moving, T)
        if best is None or c < best[2]:
            best = (T, n, c)
    T, n, c = best
    rel = stamps - stamps[0]
    t0 = stamps[0] + np.mean(rel - n * T)               # zero-mean offset vs stamps
    tau = t0 + n * T
    dn = np.diff(n)
    corr = (tau - stamps) * 1000
    print(f"T = {T * 1000:.3f} ms ({1 / T:.3f} Hz)")
    print("dn histogram:", {int(k): int(v) for k, v in zip(*np.unique(dn, return_counts=True))})
    print(f"tau - stamp: std {corr.std():.1f} ms, min {corr.min():.1f}, max {corr.max():.1f}")
    mv = moving & np.isfinite(ratio)
    agree = np.abs(ratio[mv] - dn[mv] / 2) < 0.2
    print(f"visual ratio consistent with chosen dn: {agree.mean():.3f}")
    np.savez(args.out, names=names, stamps=stamps, tau=tau, n=n, dn=dn, period=T)
    print("saved", args.out)


if __name__ == "__main__":
    main()
