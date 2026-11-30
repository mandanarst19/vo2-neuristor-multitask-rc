# =============================================================================
# AMPLITUDE BASELINE for the colour task
# Paper → new key in paper1_data.json: amplitude_baseline_60k
# =============================================================================
# Question: how much of the colour accuracy is simply reading the input amplitude?
# Colour enters only through L (V = 10.5 + 1.7·L·p). If an image has a pixel with p = 1,
# max(V) gives L directly. This script tests four amplitude-only feature sets:
#   E0  nearest-colour rule on max(V)            (no training at all)
#   E1  max(V), 1 feature                        → logistic readout
#   E2  histogram of ink-pixel voltages, 400 bins → ridge readout (same P5 ridge as the reservoir)
#                                                 → logistic readout
#   E3  the 20 largest pixel voltages, sorted     → ridge and logistic readout
# Same dataset, colours, split and protocol as the main (60k) runs. No simulation, no GPU needed.
# Runtime on Kaggle CPU: about 5–15 min in total (SMOKE: < 1 min).
# Inputs: paper1_data.json (dataset checks only). model.py is NOT needed.
# =============================================================================
SMOKE = True
CFG = dict(Vmin=10.5, Vmax=12.2, n_train=60_000, n_val=10_000, n_test=10_000, split_seed=42, nb=20)
if SMOKE: CFG.update(n_train=3000, n_val=1000, n_test=1000)
OUT = '/kaggle/working/amplitude_baseline' + ('_smoke' if SMOKE else '')
import os, sys, json, time, warnings, numpy as np, torch
os.makedirs(OUT, exist_ok=True)
from torchvision import datasets
from sklearn.linear_model import LogisticRegression

def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())

# ---------------- dataset (identical to the shared core of R1–R6) ----------------
J = json.load(open(find('paper1_data.json')))
NAMES = J['sigma0_60k_final']['color_order']
assert NAMES == ['Red', 'Green', 'Blue', 'Yellow', 'Magenta', 'Cyan', 'Orange', 'Purple', 'DkGreen', 'Gray']
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
np.random.seed(42); YC_all = np.random.randint(0, 10, 60000); YC_te_all = np.random.randint(0, 10, 10000)
assert (np.bincount(YC_te_all, minlength=10) == np.array(J['sigma0_60k_final']['confusion_color']).sum(1)).all()
mn_tr = datasets.MNIST('/kaggle/working/data', train=True, download=True)
mn_te = datasets.MNIST('/kaggle/working/data', train=False, download=True)
G_all = mn_tr.data.numpy().reshape(60000, -1).astype(np.float32) / 255
G_te_all = mn_te.data.numpy().reshape(10000, -1).astype(np.float32) / 255
YD_all, YD_te_all = mn_tr.targets.numpy(), mn_te.targets.numpy()
volts = lambda G, yc: (CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G * L[yc][:, None]).astype(np.float32)
labels = lambda yd, yc: {'digit': yd, 'color': yc, 'parity': yd % 2}
print('✓ dataset verified')

nTR, nTE = CFG['n_train'], CFG['n_test']
G_tr, G_te = G_all[:nTR], G_te_all[:nTE]
V_tr, V_te = volts(G_tr, YC_all[:nTR]), volts(G_te, YC_te_all[:nTE])
y_tr, y_te = labels(YD_all[:nTR], YC_all[:nTR]), labels(YD_te_all[:nTE], YC_te_all[:nTE])
is_val = np.zeros(nTR, bool); is_val[np.random.RandomState(CFG['split_seed']).permutation(nTR)[:CFG['n_val']]] = True

# ---------------- dataset facts: how often is p = 1 present? ----------------
pmax_tr, pmax_te = G_tr.max(1), G_te.max(1)
FACTS = dict(frac_pmax_eq_1_train=float((pmax_tr == 1).mean()), frac_pmax_eq_1_test=float((pmax_te == 1).mean()),
             pmax_test_min=float(pmax_te.min()), pmax_test_quantiles_1_5_50=[float(np.quantile(pmax_te, q)) for q in (.01, .05, .5)])
print('dataset facts:', FACTS)

# ---------------- P5 ridge (same as the shared core; float64, standardised, α per task on val) ----------------
TASKS = {'digit': 10, 'color': 10, 'parity': 2}
COLS, K_ = {}, 0
for t, m in TASKS.items(): COLS[t] = slice(K_, K_ + m); K_ += m
ALPHAS = 10.0 ** np.arange(-6, 6.01, 0.5)
def onehot(y):
    Y = -np.ones((len(y['digit']), K_)); r = np.arange(len(Y))
    Y[r, y['digit']] = 1; Y[r, 10 + y['color']] = 1; Y[r, 20 + y['parity']] = 1
    return Y
def ridge(Xtr, Xte):
    """standardise (fit stats, sd<1e-6 masked) → α per task on val → refit on fit+val → test."""
    f = lambda a: torch.tensor(a, dtype=torch.float64, device=DEV)
    fit = ~is_val; mu = Xtr[fit].mean(0); sd = Xtr[fit].std(0); const = sd < 1e-6; sd[const] = 1
    Z = lambda X: f(((X - mu) / sd) * ~const)
    Y = f(onehot(y_tr)); Ztr = Z(Xtr); Zte = Z(Xte)
    def fitpred(m, a, Zp, cols):
        Zm = Ztr[m]; zm = Zm.mean(0); ym = Y[m][:, cols].mean(0); Zc = Zm - zm
        G = Zc.T @ Zc; G.diagonal().add_(a)
        W = torch.linalg.solve(G, Zc.T @ (Y[m][:, cols] - ym))
        return ((Zp - zm) @ W + ym).argmax(1).cpu().numpy()
    mf, out = f(fit).bool(), dict(alpha={}, alpha_at_grid_edge=[], test_acc={})
    for t in TASKS:
        va = [float((fitpred(mf, a, Ztr[f(is_val).bool()], COLS[t]) == y_tr[t][is_val]).mean()) for a in ALPHAS]
        a = float(ALPHAS[int(np.argmax(va))]); out['alpha'][t] = a
        if a in (ALPHAS[0], ALPHAS[-1]): out['alpha_at_grid_edge'].append(t)
        p = fitpred(torch.ones(nTR, dtype=torch.bool, device=DEV), a, Zte, COLS[t])
        out['test_acc'][t] = float((p == y_te[t]).mean())
        if t == 'color': pc = p
    return out, pc

C_GRID = 10.0 ** np.arange(-4, 4.01, 1.0)          # wide on purpose (review: avoid grid-edge optima)
def logistic(Xtr, Xte):
    fit = ~is_val; mu = Xtr[fit].mean(0); sd = Xtr[fit].std(0); const = sd < 1e-6; sd[const] = 1
    Z = lambda X: (((X - mu) / sd)[:, ~const]).astype(np.float32)
    Ztr, Zte = Z(Xtr), Z(Xte); yc = y_tr['color']; va = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for C in C_GRID:
            m = LogisticRegression(C=C, max_iter=3000).fit(Ztr[fit], yc[fit]); va[float(C)] = float(m.score(Ztr[is_val], yc[is_val]))
        C = max(va, key=va.get)
        m = LogisticRegression(C=C, max_iter=3000).fit(Ztr, yc)
    pc = m.predict(Zte)
    return dict(C=C, C_at_grid_edge=C in (C_GRID[0], C_GRID[-1]), val_acc=va,
                test_acc={'color': float((pc == y_te['color']).mean())}), pc

def colour_stats(pc):
    yc = y_te['color']; cm = np.zeros((10, 10), int); np.add.at(cm, (yc, pc), 1)
    ix = {nm: i for i, nm in enumerate(NAMES)}; off = cm.sum() - np.trace(cm)
    pairs = sum(cm[ix[a], ix[b]] + cm[ix[b], ix[a]] for a, b in [('Red', 'DkGreen'), ('Green', 'Orange')])
    return dict(confusion_color=cm.tolist(), colour_err_in_pairs=float(pairs / max(off, 1)),
                per_class_color={NAMES[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(10)},
                acc_when_pmax_eq_1=float((pc == yc)[pmax_te == 1].mean()),
                acc_when_pmax_lt_1=float((pc == yc)[pmax_te < 1].mean()) if (pmax_te < 1).any() else None)

# ---------------- feature sets ----------------
def maxV(V): return V.max(1, keepdims=True)
NBIN = 400                                              # 4.25 mV per bin < 9.35 mV pair gap
def hist(V, G):
    idx = np.clip(((V - CFG['Vmin']) / (CFG['Vmax'] - CFG['Vmin']) * NBIN).astype(np.int64), 0, NBIN - 1)
    rows = np.repeat(np.arange(len(V)), V.shape[1]).reshape(V.shape)
    w = (G > 0).astype(np.float32)                      # ink pixels only (background is always Vmin)
    return np.bincount((rows * NBIN + idx).ravel(), weights=w.ravel(), minlength=len(V) * NBIN).reshape(len(V), NBIN).astype(np.float32)
def topk(V, k=20): return -np.sort(-V, 1)[:, :k]

RES = dict(facts=FACTS, protocol=dict(CFG, smoke=SMOKE, alpha_grid=ALPHAS.tolist(), C_grid=C_GRID.tolist(), hist_bins=NBIN))
def report(key, r, pc):
    r.update(colour_stats(pc)); RES[key] = r
    acc = ' / '.join(f'{t} {100*v:.2f}%' for t, v in r['test_acc'].items())
    print(f'{key:28s} {acc} | colour errors in the two pairs: {100*r["colour_err_in_pairs"]:.1f}%'
          + (f' | ⚠ grid edge {r.get("alpha_at_grid_edge") or ""}{" C" if r.get("C_at_grid_edge") else ""}'
             if (r.get('alpha_at_grid_edge') or r.get('C_at_grid_edge')) else ''), flush=True)
    json.dump(RES, open(f'{OUT}/amplitude_baseline.json', 'w'), indent=1)

t0 = time.time()
# E0 — nearest-colour rule (no training): colour whose full-intensity voltage is nearest to max(V)
Vfull = CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * L
pc = np.abs(maxV(V_te) - Vfull[None, :]).argmin(1)
report('E0_nearest_rule_maxV', dict(test_acc={'color': float((pc == y_te['color']).mean())}), pc)
# E1 — max(V), logistic
r, pc = logistic(maxV(V_tr), maxV(V_te)); report('E1_maxV_logistic', r, pc)
# E2 — histogram, ridge and logistic
H_tr, H_te = hist(V_tr, G_tr), hist(V_te, G_te)
r, pc = ridge(H_tr, H_te); report('E2_hist_ridge', r, pc)
r, pc = logistic(H_tr, H_te); report('E2_hist_logistic', r, pc)
# E3 — 20 largest voltages, ridge and logistic
T_tr, T_te = topk(V_tr), topk(V_te)
r, pc = ridge(T_tr, T_te); report('E3_top20_ridge', r, pc)
r, pc = logistic(T_tr, T_te); report('E3_top20_logistic', r, pc)

print(f'\nreference (paper, 60k): raw input ridge 22.32 | logistic 37.87 | coupled reservoir ridge 81.48 | '
      f'logistic 90.45 | per-pixel sigmoid ridge 88.28 | logistic 92.19 | uncoupled ridge 96.24 | logistic 96.11')
print(f'total {(time.time()-t0)/60:.1f} min | ✓ saved {OUT}/amplitude_baseline.json  → send me the full printout')
