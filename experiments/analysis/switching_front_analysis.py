"""Switching front of the coupled array (paper section 3.5) — analysis of stored simulations, no new simulation.

Input : results/fig2_sim.npz (R4_fig2_sim.py: c = 0.02, sigma = 0, first 1,000 test images; keys VB, tfirstB)
Output: printed numbers and, with --json, the dict stored as 'switching_front_fig2sim' in results/paper1_data.json
Usage : python switching_front_analysis.py results/fig2_sim.npz [--json out.json]

Definitions (as in the paper):
  background pixel: input voltage equal to V_min (p = 0); distance r: Euclidean distance to the nearest ink pixel, rounded.
  delay(r): per image, median first-switch time of background pixels at distance r minus that of the far background
            (r >= 10); the reported value is the median over images.
  reach: per image, the largest r whose delay is more than 20 ns; median and quartiles over images.
  slope: per image, linear fit of the median first-switch time against r for r = 1..5 (ns per pixel).
  linear steady state: heat equation S_env*T_i + S_couple*sum_j (T_i - T_j) = P*delta_i0 on a large 2D lattice;
            ratio T(r)/T(0) along a lattice axis, and thermal length ell = (S_couple/S_env)^(1/2), S_env = 0.92 S_th.
"""
import sys, json, numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags, kron, identity
from scipy.sparse.linalg import spsolve

z = np.load(sys.argv[1])
V, TF = z['VB'].astype(np.float64), z['tfirstB'].astype(np.float64)
VMIN = 10.5
delays, reach, slope, far_all = {r: [] for r in range(1, 11)}, [], [], []
for v, tf in zip(V, TF):
    ink = (v > VMIN + 1e-3).reshape(28, 28)
    D = np.rint(distance_transform_edt(~ink)).reshape(-1)
    bg = ~ink.reshape(-1)
    far = bg & (D >= 10)
    if far.sum() == 0:
        continue
    t_far = np.median(tf[far]); far_all.append(t_far)
    med = {}
    for r in range(1, 11):
        m = bg & (D == r)
        if m.sum():
            med[r] = np.median(tf[m]); delays[r].append(med[r] - t_far)
    rr = [r for r in med if med[r] - t_far < -20]
    reach.append(max(rr) if rr else 0)
    xs = [r for r in range(1, 6) if r in med]
    if len(xs) >= 2:
        slope.append(np.polyfit(xs, [med[r] for r in xs], 1)[0])

out = dict(delay_ns_median={str(r): float(np.median(d)) for r, d in delays.items() if d},
           reach_px_median=float(np.median(reach)), reach_px_quartiles=[float(q) for q in np.percentile(reach, [25, 75])],
           slope_ns_per_px_median=float(np.median(slope)),
           slope_quartiles=[float(q) for q in np.percentile(slope, [25, 75])],
           far_background_t_first_ns_median=float(np.median(far_all)))

def lattice_ratio(c, n=81, senv=0.92):
    """Steady-state temperature profile of one heated device on an n x n lattice (zero-flux edges)."""
    one = np.ones(n); L1 = diags([-one[:-1], 2 * one, -one[:-1]], [-1, 0, 1]).tolil()
    L1[0, 0] = L1[-1, -1] = 1                                  # zero-flux boundaries
    L = kron(L1, identity(n)) + kron(identity(n), L1)
    A = (senv * identity(n * n) + c * L).tocsc()
    b = np.zeros(n * n); k = (n // 2) * n + n // 2; b[k] = 1.0
    T = spsolve(A, b).reshape(n, n); m = n // 2
    return dict(ell_px=float(np.sqrt(c / senv)), ratio_r=[float(T[m, m + r] / T[m, m]) for r in range(1, 5)])

out['linear_steady_state'] = {f'{c:g}': lattice_ratio(c) for c in (0.005, 0.01, 0.02, 0.03, 0.04)}
print(json.dumps(out, indent=1))
if '--json' in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
