# =============================================================================
# E1 — Linear-blur control: Gaussian blur of the input voltage field, then per-pixel sigmoids — Paper 1
# =============================================================================
# Question: does a LINEAR local spatial mixing of the input (no dynamics) reproduce the coupling trade-off
# (digit/parity gain, color loss)? Compare the blur curve with the array's c-sweep (reduced protocol):
#   c = 0     : 85.97 / 94.04 / 89.21   (digit / color / parity)
#   c = 0.02  : 90.19 / 78.99 / 92.56
# Pipeline (CPU only, no VO2 simulation):
#   V (Colored MNIST, as in the paper) -> Gaussian blur, width sigma_b px, zero-flux boundary (mode='nearest')
#   -> 20 sigmoids per pixel, 1/(1+exp(-(V-θ_k)/w)), θ_k = quantiles of the blurred ink-region voltages (train fit split)
#   -> standardise -> ridge readout P5 (α per task on validation), same split as all reduced-protocol runs.
# Blurring V or L·p is equivalent: V = Vmin + ΔV·L·p is affine and the kernel is normalised.
# w is selected on validation from W_GRID (one w shared by the three tasks: highest mean validation accuracy),
# as for the sigmoid baseline in Appendix B.
#
# Inputs : none (internet ON for MNIST). Accelerator: none needed (CPU).
# Outputs: /kaggle/working/blur_sigmoid/blur{σ}_w{w}.json (one per condition, skipped if present) + summary.
# Runtime: ~9 min per (σ_b, w) readout -> 9 σ_b × 3 w ≈ 4 h. Resume-safe: rerun the cell, finished conditions skip.
# HOW TO RUN: SMOKE = True first (~3 min, tiny data), send the output; then SMOKE = False, Save & Run All.
# =============================================================================
import os, gc, json, time, numpy as np, torch
from scipy.ndimage import gaussian_filter
from scipy.special import expit
from torchvision import datasets

SMOKE = True
SIGMAS = [0.0, 0.15, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]          # px
W_GRID = [0.0025, 0.010, 0.0425]                                  # V (2.5, 10, 42.5 mV; subset of the Appendix B grid)
CFG = dict(Vmin=10.5, Vmax=12.2, n_train=20_000, n_val=4_000, n_test=10_000, split_seed=42, n_sig=20)
if SMOKE:
    SIGMAS, W_GRID = [0.0, 1.0], [0.010]
    CFG.update(n_train=600, n_val=200, n_test=400)
OUT = '/kaggle/working/blur_sigmoid' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())
np.random.seed(0); torch.manual_seed(0)

# ---------------- dataset: identical to the paper (palette, color labels seed 42) ----------------
NAMES = ['Red', 'Green', 'Blue', 'Yellow', 'Magenta', 'Cyan', 'Orange', 'Purple', 'DkGreen', 'Gray']
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
np.random.seed(42); YC_all = np.random.randint(0, 10, 60000); YC_te_all = np.random.randint(0, 10, 10000)
mn_tr = datasets.MNIST('/kaggle/working/data', train=True, download=True)
mn_te = datasets.MNIST('/kaggle/working/data', train=False, download=True)
nTR, nTE = CFG['n_train'], CFG['n_test']
G_tr = mn_tr.data[:nTR].numpy().astype(np.float32) / 255          # (n, 28, 28)
G_te = mn_te.data[:nTE].numpy().astype(np.float32) / 255
y_tr = {'digit': mn_tr.targets[:nTR].numpy(), 'color': YC_all[:nTR]}
y_te = {'digit': mn_te.targets[:nTE].numpy(), 'color': YC_te_all[:nTE]}
for d in (y_tr, y_te): d['parity'] = d['digit'] % 2
V_tr = CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G_tr * L[y_tr['color']][:, None, None]
V_te = CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G_te * L[y_te['color']][:, None, None]
is_val = np.zeros(nTR, bool)
is_val[np.random.RandomState(CFG['split_seed']).permutation(nTR)[:CFG['n_val']]] = True
fit = ~is_val
print(f'✓ Colored MNIST | train {nTR} (val {CFG["n_val"]}), test {nTE}', flush=True)

def blur(V, s):
    if s == 0: return V.reshape(len(V), -1)
    return np.stack([gaussian_filter(v, s, mode='nearest', truncate=4.0) for v in V]).reshape(len(V), -1)

def sigmoid_feats(Vb, theta, w):
    out = np.empty((len(Vb), Vb.shape[1] * len(theta)), np.float32)
    for i0 in range(0, len(Vb), 2000):
        x = Vb[i0:i0 + 2000, :, None]
        out[i0:i0 + 2000] = expit((x - theta[None, None, :]) / w).reshape(len(x), -1)   # overflow-safe
    return out

# ---------------- P5 readout (identical to coupling_sweep_kaggle.py) ----------------
TASKS = {'digit': 10, 'color': 10, 'parity': 2}
COLS, k_ = {}, 0
for t, m in TASKS.items(): COLS[t] = slice(k_, k_ + m); k_ += m
ALPHAS = 10.0 ** np.arange(-6, 6.01, 0.5)

def onehot(y):
    Y = -np.ones((len(y['digit']), k_)); r = np.arange(len(Y))
    for t in TASKS: Y[r, COLS[t].start + y[t]] = 1
    return Y

def readout(Xtr, Xte):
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
    acc = {t: float((pred[t] == y_te[t]).mean()) for t in TASKS}
    cm = np.zeros((10, 10), int); np.add.at(cm, (y_te['color'], pred['color']), 1)
    return dict(test_acc=acc, alpha=best, val_best={t: max(va[t]) for t in TASKS}, val_acc=va,
                n_masked=int(const.sum()), confusion_color=cm.tolist(),
                pred={t: pred[t].astype(int).tolist() for t in TASKS})       # kept for paired tests (McNemar)

# ---------------- runs ----------------
for s in SIGMAS:
    Vb_tr, Vb_te = blur(V_tr, s), blur(V_te, s)
    ink = Vb_tr[fit] > CFG['Vmin'] + 1e-3                                   # blurred ink region (train fit split)
    theta = np.quantile(Vb_tr[fit][ink], np.linspace(0, 1, CFG['n_sig'] + 2)[1:-1]).astype(np.float32)
    for w in W_GRID:
        name = f'blur{s:.2f}_w{1000*w:.1f}mV'; path = f'{OUT}/{name}.json'
        if os.path.exists(path):
            a = json.load(open(path))['test_acc']; print(f'{name}: done — skip'); continue
        t0 = time.time()
        r = readout(sigmoid_feats(Vb_tr, theta, w), sigmoid_feats(Vb_te, theta, w))
        r.update(name=name, sigma_b_px=s, w_V=w, theta_V=theta.tolist(), ink_frac_blurred=float(ink.mean()),
                 protocol=dict(**CFG, smoke=SMOKE, blur="scipy gaussian_filter, mode='nearest', truncate=4",
                               readout='P5 ridge, α per task on val, refit on all train'),
                 minutes=(time.time() - t0) / 60)
        json.dump(r, open(path, 'w')); a = r['test_acc']
        print(f'{name:24s}: digit {100*a["digit"]:6.2f} | color {100*a["color"]:6.2f} | parity {100*a["parity"]:6.2f}'
              f' | {r["minutes"]:.1f} min', flush=True)
        gc.collect()
    del Vb_tr, Vb_te; gc.collect()

# ---------------- summary: per σ_b, the w with the highest mean validation accuracy ----------------
print('\n========== SUMMARY (test accuracy, %, reduced protocol; w selected on validation) ==========')
rows = []
for s in SIGMAS:
    cand = [json.load(open(f'{OUT}/blur{s:.2f}_w{1000*w:.1f}mV.json')) for w in W_GRID
            if os.path.exists(f'{OUT}/blur{s:.2f}_w{1000*w:.1f}mV.json')]
    if not cand: continue
    r = max(cand, key=lambda r: np.mean(list(r['val_best'].values()))); a = r['test_acc']
    rows.append(dict(sigma_b=s, w_mV=1000 * r['w_V'], **{t: a[t] for t in TASKS}))
    print(f'σ_b = {s:4.2f} px (w {1000*r["w_V"]:5.1f} mV): digit {100*a["digit"]:6.2f} | '
          f'color {100*a["color"]:6.2f} | parity {100*a["parity"]:6.2f}')
json.dump(rows, open(f'{OUT}/summary_selected.json', 'w'), indent=1)
print('array (same protocol):  c = 0    : digit  85.97 | color  94.04 | parity  89.21')
print('                        c = 0.02 : digit  90.19 | color  78.99 | parity  92.56')
