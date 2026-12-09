# =============================================================================
# E14 — Spike readout of Zhang et al. [43] vs the analog current readout of this paper — Paper 1
# =============================================================================
# Spike features follow the description in [43] (Methods, "Reservoir setup"): spikes are the local maxima of
# each device current; the spike train is coarse-grained into 500-ns windows, and each window is 1 if it holds
# a spike and 0 otherwise -> 28 × 28 × 20 binary features. A local maximum counts as a spike if the current
# exceeds a height threshold H (their code is not used here, so H is stated explicitly): H = 1 mA (main) and
# H = 0 (every local maximum, variant).
# Analog features: max current per 500-ns window (this paper). Both feature sets come from the SAME simulation.
# Same reservoir, reduced protocol (20k / 4k / 10k), ridge readout (P5) as coupling_sweep_kaggle.py; σ = 0;
# S_env fixed at 0.92 Sth, S_couple = c·Sth; c ∈ {0, 0.02}.
# Reproduction check (analog): c = 0 -> 85.97 / 94.04 / 89.21 ; c = 0.02 -> 90.19 / 78.99 / 92.56.
# Inputs : model.py. Internet ON (MNIST). GPU T4.
# Outputs: /kaggle/working/spike_analog/<c>_<features>.json (skipped if present) + summary.
# Runtime: ~3.5 min simulation per c + 3 readouts × ~9 min -> ≈ 1 h in total.
# HOW TO RUN: SMOKE = True (~4 min) → send output; then SMOKE = False, Save & Run All; send the summary.
# =============================================================================
import os, sys, gc, json, time, importlib, numpy as np, torch
from torchvision import datasets

SMOKE = True
CFG = dict(dt=10, t_max=10_000, T_base=325, R0=12.0, cth=0.15, couple=0.02, c0=1.0, Vmin=10.5, Vmax=12.2,
           nb=20, n_train=20_000, n_val=4_000, n_test=10_000, split_seed=42, batch=500)
C_LIST, H_LIST = [0.020, 0.000], [1.0, 0.0]                       # H in mA (model current unit)
if SMOKE:
    CFG.update(n_train=300, n_val=100, n_test=200, batch=100); C_LIST = [0.020]
OUT = '/kaggle/working/spike_analog' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
assert model.VO2.reversal.__name__ == 'reversal'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())

# ---------------- data (identical to the paper) ----------------
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
np.random.seed(42); YC = np.random.randint(0, 10, 60000); YCt = np.random.randint(0, 10, 10000)
mn_tr = datasets.MNIST('/kaggle/working/data', train=True, download=True)
mn_te = datasets.MNIST('/kaggle/working/data', train=False, download=True)
nTR, nTE = CFG['n_train'], CFG['n_test']
G_tr = mn_tr.data[:nTR].numpy().reshape(nTR, -1).astype(np.float32) / 255
G_te = mn_te.data[:nTE].numpy().reshape(nTE, -1).astype(np.float32) / 255
y_tr = {'digit': mn_tr.targets[:nTR].numpy(), 'color': YC[:nTR]}
y_te = {'digit': mn_te.targets[:nTE].numpy(), 'color': YCt[:nTE]}
for d in (y_tr, y_te): d['parity'] = d['digit'] % 2
volts = lambda G, yc: (CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G * L[yc][:, None]).astype(np.float32)
V_tr, V_te = volts(G_tr, y_tr['color']), volts(G_te, y_te['color'])
is_val = np.zeros(nTR, bool)
is_val[np.random.RandomState(CFG['split_seed']).permutation(nTR)[:CFG['n_val']]] = True
fit = ~is_val

# ---------------- reservoir: analog and spike features from one run ----------------
NS = CFG['t_max'] // CFG['dt']; SPB = NS // CFG['nb']
def reset_vo2(c):
    v = c.VO2; T0 = torch.full((v.N,), CFG['T_base'] - 0.1, device=DEV)
    v.delta = torch.ones(v.N, device=DEV); v.reversed = torch.zeros(v.N, device=DEV)
    v.gr = v.g_major(T0); v.Tr = T0.clone(); v.Tpr = v.Tpr_func(); v.T_last = T0.clone()

def make_reservoir(cval, B):
    with torch.device(DEV):
        c = model.Circuit2D(B, 28, 28, 0.0, CFG['R0'], 0.0, CFG['cth'], CFG['couple'], 1.0, CFG['T_base'])
    c.C0 = c.C0 * CFG['c0']; c.R0C0 = c.R0 * c.C0; c.S_couple = cval * c.Sth
    assert abs(c.S_env - 0.92 * c.Sth) < 1e-12
    return c

def extract(cval, V):
    n, B, nb = len(V), CFG['batch'], CFG['nb']
    XA = np.zeros((n, 784 * nb), np.float32)
    XS = {h: np.zeros((n, 784 * nb), np.uint8) for h in H_LIST}
    nspk = {h: 0 for h in H_LIST}
    c = make_reservoir(cval, B)
    for i0 in range(0, n, B):
        i1 = min(i0 + B, n); Vb = V[i0:i1]
        if i1 - i0 < B: Vb = np.vstack([Vb, np.full((B - (i1 - i0), 784), CFG['Vmin'], np.float32)])
        with torch.device(DEV):
            reset_vo2(c); c.set_input(V=torch.as_tensor(Vb))
            y = torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)
            fa = torch.full((B, 784, nb), -float('inf'))
            fs = {h: torch.zeros(B, 784, nb, dtype=torch.bool) for h in H_LIST}
            I2 = I1 = None
            for i in range(NS):
                dy = c.step(0, y); I0 = c.IR.clone(); b = i // SPB
                fa[:, :, b] = torch.maximum(fa[:, :, b], I0)
                if I2 is not None:                                    # I1 (step i−1) is a local maximum?
                    peak = (I1 > I2) & (I1 >= I0); bprev = (i - 1) // SPB
                    for h in H_LIST: fs[h][:, :, bprev] |= peak & (I1 > h)
                I2, I1 = I1, I0
                y = y + dy * CFG['dt']
        k = i1 - i0
        XA[i0:i1] = fa.reshape(B, -1).cpu().numpy()[:k]
        for h in H_LIST:
            XS[h][i0:i1] = fs[h].reshape(B, -1).cpu().numpy()[:k]
            nspk[h] += int(fs[h][:k].sum())
    del c; torch.cuda.empty_cache() if DEV == 'cuda' else None
    return XA, XS, {h: nspk[h] / n / 784 for h in H_LIST}            # spike-bins per device per image

# ---------------- P5 ridge readout (identical to coupling_sweep_kaggle.py) ----------------
TASKS = {'digit': 10, 'color': 10, 'parity': 2}
COLS, k_ = {}, 0
for t, m in TASKS.items(): COLS[t] = slice(k_, k_ + m); k_ += m
ALPHAS = 10.0 ** np.arange(-6, 6.01, 0.5)
def onehot(y):
    Y = -np.ones((len(y['digit']), k_)); r = np.arange(len(Y))
    for t in TASKS: Y[r, COLS[t].start + y[t]] = 1
    return Y
def readout(Xtr, Xte):
    Xtr = Xtr.astype(np.float32, copy=False); Xte = Xte.astype(np.float32, copy=False)
    mu = Xtr[fit].mean(0, dtype=np.float64); sd = Xtr[fit].std(0, dtype=np.float64)
    const = sd < 1e-6; sd[const] = 1.0
    std = lambda X: torch.from_numpy(np.where(const, 0.0, (X - mu) / sd))
    Zf, Zv, Zt = std(Xtr[fit]), std(Xtr[is_val]), std(Xte)
    Y = torch.from_numpy(onehot(y_tr)); Yf, Yv = Y[torch.from_numpy(fit)], Y[torch.from_numpy(is_val)]
    nf = len(Zf); mf, yf = Zf.mean(0), Yf.mean(0)
    Gf = Zf.T @ Zf; Gv = Zv.T @ Zv; ZYf = Zf.T @ Yf; ZYv = Zv.T @ Yv
    lam, Q = torch.linalg.eigh(Gf - nf * torch.outer(mf, mf)); lam = lam.clamp(min=0)
    Pm = Q.T @ (ZYf - nf * torch.outer(mf, yf)); A = (Zv - mf) @ Q; del Q
    yv = {t: y_tr[t][is_val] for t in TASKS}; va = {t: [] for t in TASKS}
    for a in ALPHAS:
        S = A @ (Pm / (lam + a)[:, None]) + yf
        for t in TASKS: va[t].append(float((S[:, COLS[t]].argmax(1).numpy() == yv[t]).mean()))
    del A, Pm, lam
    best = {t: float(ALPHAS[int(np.argmax(va[t]))]) for t in TASKS}
    n = nTR; m = (Zf.sum(0) + Zv.sum(0)) / n; ym = Y.mean(0)
    Gc = Gf + Gv - n * torch.outer(m, m); ZYc = ZYf + ZYv - n * torch.outer(m, ym); del Gf, Gv
    Id = torch.eye(Gc.shape[0], dtype=torch.float64); pred = {}
    for t in TASKS:
        Lc, info = torch.linalg.cholesky_ex(Gc + best[t] * Id)
        W = torch.cholesky_solve(ZYc[:, COLS[t]], Lc) if int(info) == 0 else \
            torch.linalg.lstsq(Gc + best[t] * Id, ZYc[:, COLS[t]]).solution
        pred[t] = ((Zt - m) @ W + ym[COLS[t]]).argmax(1).numpy(); del Lc, W
    del Gc, ZYc, Id, Zf, Zv, Zt; gc.collect()
    cm = np.zeros((10, 10), int); np.add.at(cm, (y_te['color'], pred['color']), 1)
    return dict(test_acc={t: float((pred[t] == y_te[t]).mean()) for t in TASKS}, alpha=best,
                alpha_at_grid_edge=[t for t in TASKS if best[t] in (ALPHAS[0], ALPHAS[-1])],
                n_masked=int(const.sum()), confusion_color=cm.tolist(),
                pred={t: pred[t].astype(int).tolist() for t in TASKS})

def show(name, r):
    a = r['test_acc']
    print(f'{name:26s}: digit {100*a["digit"]:6.2f} | color {100*a["color"]:6.2f} | parity {100*a["parity"]:6.2f}'
          + (f'  ⚠ α at grid edge {r["alpha_at_grid_edge"]}' if r['alpha_at_grid_edge'] else ''), flush=True)

# ---------------- runs ----------------
REF = {0.0: (85.97, 94.04, 89.21), 0.02: (90.19, 78.99, 92.56)}
for cval in C_LIST:
    names = [f'c{cval:.3f}_analog'] + [f'c{cval:.3f}_spike_H{h:g}mA' for h in H_LIST]
    if all(os.path.exists(f'{OUT}/{n}.json') for n in names):
        for n in names: show(n, json.load(open(f'{OUT}/{n}.json')))
        continue
    t0 = time.time()
    XAtr, XStr, rate_tr = extract(cval, V_tr); XAte, XSte, rate_te = extract(cval, V_te)
    print(f'c = {cval:.3f}: simulation {(time.time()-t0)/60:.1f} min | spike-bins per device (test): '
          + ', '.join(f'H {h:g} mA: {rate_te[h]:.2f}' for h in H_LIST), flush=True)
    jobs = [(names[0], XAtr, XAte, None)] + [(names[1 + j], XStr[h], XSte[h], h) for j, h in enumerate(H_LIST)]
    for name, Xa, Xb, h in jobs:
        p = f'{OUT}/{name}.json'
        if os.path.exists(p): show(name, json.load(open(p))); continue
        r = readout(Xa, Xb)
        r.update(name=name, couple=cval, features='analog max current per 500-ns bin' if h is None else
                 f'binary spike per 500-ns bin (local maximum of current above {h:g} mA), as described in [43]',
                 spike_bins_per_device_test=None if h is None else rate_te[h],
                 protocol=dict(**CFG, smoke=SMOKE, readout='P5 ridge'))
        json.dump(r, open(p, 'w')); show(name, r)
        if h is None and not SMOKE:
            ok = all(abs(100 * r['test_acc'][t] - v) < 0.05 for t, v in zip(TASKS, REF[round(cval, 3)]))
            print('    REPRODUCTION CHECK (analog):', 'PASS' if ok else 'FAIL — send me the output', flush=True)
    del XAtr, XAte, XStr, XSte; gc.collect()

print('\n========== SUMMARY (test accuracy %, reduced protocol, σ = 0, ridge) ==========')
for cval in C_LIST:
    for n in [f'c{cval:.3f}_analog'] + [f'c{cval:.3f}_spike_H{h:g}mA' for h in H_LIST]:
        p = f'{OUT}/{n}.json'
        if os.path.exists(p): show(n, json.load(open(p)))
