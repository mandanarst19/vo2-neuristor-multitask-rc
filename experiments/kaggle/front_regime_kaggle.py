# =============================================================================
# Propagation of the switching front: regime diagram, front speed, 2D array at lowered V_min (paper section 3.5)
# =============================================================================
# Model: Zhang et al. Circuit2D (model.py, original reversal rule), Euler, dt = 10 ns, f = 0.15, T_base = 325 K,
# R0 = 12 kΩ, C0 × 1.0, S_env fixed at 0.92 Sth, S_couple = c·Sth (as in all paper runs), σ = 0.
#
# Part 1 — threshold of an isolated device: V_bg* = largest constant input at which one uncoupled device does
#          not switch within t_max; self-switching time t_self(V) for V above it (t_max = 10 and 20 µs).
# Part 2 — 1D chain (E5): N = 60 devices (Circuit2D with Nx = 1: the vertical neighbours are replicate copies and
#          contribute nothing). Device 0 is a seed at V_seed = 12.2 V; devices 1..N−1 at V_b.
#          Sweep c × V_b. For each device: first switch time. A device is "front-driven" if it switches earlier
#          than an isolated device at V_b would (t_self(V_b) − 50 ns, or at all if V_b < V_bg*).
#          d* = number of consecutive front-driven devices from the seed. Regimes:
#            none (d* = 0) | finite front (0 < d* < N−1) | propagating (d* = N−1) — and a flag 'bulk' when the
#            background self-switches within t_max. Front speed: linear fit of t_first vs distance (ns per device).
# Part 3 — 2D array (E4): first N_IMG test images, encoding V = V_min' + 1.7 V · L · p (span as in the paper),
#          V_min' ∈ {10.5 (paper), and values below V_bg*}, c ∈ C2D. Distance of each background pixel to the
#          nearest ink pixel (Euclidean distance transform). Per distance d: fraction of background pixels that
#          switch (front-driven) and median first-switch time. d50 = largest d at which ≥ 50 % switch.
# Notes: float32 as in the paper runs. The published reversal rule gates on max |ΔT| over the whole batch;
#        conditions in one batch therefore share that gate, exactly as images do in the paper's batches.
# Outputs: /kaggle/working/front_regime/{threshold,chain_c*,array_*}.json + summary. Resume: finished parts skip.
# Runtime: GPU T4; Part 1 < 1 min, Part 2 ~1 min per c, Part 3 ~1 min per (V_min', c). Total ≈ 30–45 min.
# HOW TO RUN: SMOKE = True (~3 min) → send output; then SMOKE = False, Save & Run All; send the folder + output.
# =============================================================================
import os, sys, json, time, importlib, numpy as np, torch
from scipy.ndimage import distance_transform_edt
from torchvision import datasets

SMOKE = True
DT, T_BASE, R0, CTH, C0F, VMIN0, SPAN = 10, 325, 12.0, 0.15, 1.0, 10.5, 1.7
T_MAX_LIST = [10_000, 20_000]                                   # ns (Part 1)
T_MAX = 20_000                                                  # ns (Parts 2 and 3)
N_CHAIN, V_SEED = 60, 12.2
C_CHAIN = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08]
C2D = [0.0, 0.005, 0.01, 0.02, 0.04]
N_IMG = 50
if SMOKE:
    T_MAX_LIST, T_MAX, N_CHAIN = [10_000], 10_000, 30
    C_CHAIN, C2D, N_IMG = [0.0, 0.02], [0.0, 0.02], 8
OUT = '/kaggle/working/front_regime' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
assert model.VO2.reversal.__name__ == 'reversal'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.manual_seed(0); np.random.seed(0)
print('device:', DEV, flush=True)

def make(B, Nx, Ny, c):
    with torch.device(DEV):
        k = model.Circuit2D(B, Nx, Ny, 0.0, R0, 0.0, CTH, 0.02, 1.0, T_BASE)
    k.C0 = k.C0 * C0F; k.R0C0 = k.R0 * k.C0
    k.S_env = 0.92 * k.Sth; k.S_couple = c * k.Sth                  # as in every paper run
    return k

def reset_vo2(k):
    v = k.VO2; T0 = torch.full((v.N,), T_BASE - 0.1, device=DEV)
    v.delta = torch.ones(v.N, device=DEV); v.reversed = torch.zeros(v.N, device=DEV)
    v.gr = v.g_major(T0); v.Tr = T0.clone(); v.Tpr = v.Tpr_func(); v.T_last = T0.clone()

def first_switch(k, V, t_max):
    """V: (B, N) volts. Returns first metallic-onset time (ns, −1 if never) and number of switches."""
    B, N = V.shape
    with torch.device(DEV):
        reset_vo2(k); k.set_input(V=torch.as_tensor(V, dtype=torch.float32))
        y = torch.stack([torch.zeros(B, N), torch.full((B, N), float(T_BASE))], dim=1)
        R_init = k.VO2.R(y[:, 1].reshape(-1)).reshape(B, N)
        prev = torch.zeros(B, N, dtype=torch.bool); tf = torch.full((B, N), -1.0)
        nsw = torch.zeros(B, N, dtype=torch.int32)
        for i in range(t_max // DT):
            met = k.VO2.R(y[:, 1].reshape(-1)).reshape(B, N) < 0.2 * R_init
            on = met & ~prev; nsw += on.int(); tf[on & (tf < 0)] = i * DT; prev = met
            y = y + k.step(0, y) * DT
    return tf.cpu().numpy(), nsw.cpu().numpy()

# ---------------- Part 1: isolated-device threshold ----------------
p1 = f'{OUT}/threshold.json'
if os.path.exists(p1):
    TH = json.load(open(p1))
else:
    TH = {}
    Vg = np.round(np.arange(9.0, 10.80001, 0.01), 3)
    for tm in T_MAX_LIST:
        k = make(len(Vg), 1, 1, 0.0)
        tf, ns = first_switch(k, Vg[:, None], tm)
        tf = tf[:, 0]; no = Vg[tf < 0]
        TH[str(tm)] = dict(V=Vg.tolist(), t_self_ns=tf.tolist(), n_switch=ns[:, 0].tolist(),
                           V_bg_star=float(no.max()) if len(no) else None)
        print(f'Part 1, t_max = {tm/1000:.0f} µs: V_bg* = {TH[str(tm)]["V_bg_star"]} V | '
              f't_self(10.5 V) = {tf[np.argmin(abs(Vg-10.5))]:.0f} ns', flush=True)
    json.dump(TH, open(p1, 'w'), indent=1)
Vstar = TH[str(T_MAX)]['V_bg_star']; Vth = np.array(TH[str(T_MAX)]['V']); tself = np.array(TH[str(T_MAX)]['t_self_ns'])
def t_self(V):                                                  # isolated self-switching time at V (inf if none)
    t = tself[np.argmin(abs(Vth - V))]; return np.inf if t < 0 else t
print(f'V_bg* (t_max = {T_MAX/1000:.0f} µs) = {Vstar} V', flush=True)

def front_metrics(tf_row, Vb, tmax):
    """tf_row: first-switch times along distance 1..N−1 (seed excluded)."""
    ts = t_self(Vb); lim = ts - 50 if np.isfinite(ts) else tmax + 1
    drv = (tf_row >= 0) & (tf_row < lim)
    d = 0
    while d < len(drv) and drv[d]: d += 1
    v = None
    if d >= 4:
        x = np.arange(1, d + 1); v = float(np.polyfit(x, tf_row[:d], 1)[0])     # ns per device
    reg = 'none' if d == 0 else ('propagating' if d == len(drv) else 'finite')
    return dict(d_star=int(d), regime=reg, bulk=bool(np.isfinite(ts) and ts < tmax),
                ns_per_device=v, t_self_ns=None if not np.isfinite(ts) else float(ts))

# ---------------- Part 2: 1D chain regime diagram ----------------
Vb_grid = np.round(np.concatenate([np.arange(Vstar - 1.0, Vstar - 0.2, 0.1),
                                   np.arange(Vstar - 0.2, Vstar + 0.06, 0.02),
                                   np.arange(Vstar + 0.1, 10.61, 0.1)]), 3)
if SMOKE: Vb_grid = np.round(np.array([Vstar - 0.4, Vstar - 0.1, Vstar, 10.5]), 3)
for c in C_CHAIN:
    p2 = f'{OUT}/chain_c{c:.3f}.json'
    if os.path.exists(p2): print(f'chain c = {c}: done — skip'); continue
    t0 = time.time()
    V = np.tile(Vb_grid[:, None], (1, N_CHAIN)).astype(np.float32); V[:, 0] = V_SEED
    k = make(len(Vb_grid), 1, N_CHAIN, c)
    tf, ns = first_switch(k, V, T_MAX)
    rows = [dict(V_b=float(vb), **front_metrics(tf[i, 1:], vb, T_MAX), t_first_ns=tf[i].tolist())
            for i, vb in enumerate(Vb_grid)]
    json.dump(dict(c=c, N=N_CHAIN, V_seed=V_SEED, t_max_ns=T_MAX, V_bg_star=Vstar, rows=rows), open(p2, 'w'))
    reg = ' '.join({'none': '.', 'finite': 'f', 'propagating': 'P'}[r['regime']] + ('b' if r['bulk'] else '')
                   for r in rows)
    print(f'chain c = {c:.3f} ({time.time()-t0:.0f} s): {reg}', flush=True)

# ---------------- Part 3: 2D array, lowered background voltage ----------------
NAMES = ['Red', 'Green', 'Blue', 'Yellow', 'Magenta', 'Cyan', 'Orange', 'Purple', 'DkGreen', 'Gray']
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
np.random.seed(42); _ = np.random.randint(0, 10, 60000); YC_te = np.random.randint(0, 10, 10000)
mn_te = datasets.MNIST('/kaggle/working/data', train=False, download=True)
G = mn_te.data[:N_IMG].numpy().reshape(N_IMG, -1).astype(np.float32) / 255
ink = G > 0
DIST = np.stack([distance_transform_edt(~m.reshape(28, 28)).reshape(-1) for m in ink])   # 0 on ink pixels
VMINS = [VMIN0, round(Vstar - 0.05, 3), round(Vstar - 0.2, 3), round(Vstar - 0.5, 3)]
if SMOKE: VMINS = [VMIN0, round(Vstar - 0.2, 3)]
DBINS = np.arange(1, 11)
for vm in VMINS:
    for c in C2D:
        p3 = f'{OUT}/array_vmin{vm:.3f}_c{c:.3f}.json'
        if os.path.exists(p3): print(f'array V_min {vm}, c {c}: done — skip'); continue
        t0 = time.time()
        V = (vm + SPAN * G * L[YC_te[:N_IMG]][:, None]).astype(np.float32)
        k = make(N_IMG, 28, 28, c)
        tf, ns = first_switch(k, V, T_MAX)
        ts = t_self(vm); lim = ts - 50 if np.isfinite(ts) else T_MAX + 1
        prof, d50 = [], []
        for d in DBINS:
            m = (~ink) & (np.rint(DIST) == d)
            if m.sum() == 0: prof.append(None); continue
            drv = (tf[m] >= 0) & (tf[m] < lim)
            prof.append(dict(d=int(d), n=int(m.sum()), frac_switched=float(drv.mean()),
                             t_first_median_ns=float(np.median(tf[m][drv])) if drv.any() else None))
        for i in range(N_IMG):
            dd = 0
            for d in DBINS:
                m = (~ink[i]) & (np.rint(DIST[i]) == d)
                if m.sum() and ((tf[i][m] >= 0) & (tf[i][m] < lim)).mean() >= 0.5: dd = int(d)
                else: break
            d50.append(dd)
        ink_sw = float((tf[ink] >= 0).mean())
        res = dict(V_min=vm, c=c, n_img=N_IMG, t_max_ns=T_MAX, t_self_bg_ns=None if not np.isfinite(ts) else float(ts),
                   ink_switched_frac=ink_sw, profile=prof, d50_per_image=d50, d50_median=float(np.median(d50)),
                   switches_mean_ink=float(ns[ink].mean()), switches_mean_bg=float(ns[~ink].mean()))
        json.dump(res, open(p3, 'w'))
        fr = ' '.join('-' if p is None else f'{p["frac_switched"]:.2f}' for p in prof[:6])
        print(f'array V_min {vm:.3f} c {c:.3f} ({time.time()-t0:.0f} s): ink switched {ink_sw:.2f} | '
              f'd50 median {res["d50_median"]:.1f} | frac(d = 1..6) {fr}', flush=True)

# ---------------- summary ----------------
print('\n========== SUMMARY ==========')
print(f'V_bg* = {Vstar} V (isolated device does not switch within {T_MAX/1000:.0f} µs)')
print('Chain (seed 12.2 V; d* and ns/device at selected V_b):')
for c in C_CHAIN:
    p2 = f'{OUT}/chain_c{c:.3f}.json'
    if not os.path.exists(p2): continue
    R = json.load(open(p2))['rows']
    sub = [r for r in R if r['V_b'] <= Vstar + 1e-9][-4:]
    print(f'  c = {c:.3f}: ' + ' | '.join(f'V_b {r["V_b"]:.2f}: {r["regime"][:4]} d*={r["d_star"]}'
                                          + (f' v={r["ns_per_device"]:.0f}ns/dev' if r['ns_per_device'] else '')
                                          for r in sub))
print('Array (median d50, px):')
for vm in VMINS:
    line = []
    for c in C2D:
        p3 = f'{OUT}/array_vmin{vm:.3f}_c{c:.3f}.json'
        if os.path.exists(p3): line.append(f'c {c:.3f}: {json.load(open(p3))["d50_median"]:.1f}')
    print(f'  V_min {vm:.3f}: ' + ' | '.join(line))
