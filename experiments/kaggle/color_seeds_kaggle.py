# =============================================================================
# Two further color assignments (paper section 3.4) — Paper 1
# =============================================================================
# The paper draws the color of each image once (np.random.seed(42)). Here: color seeds 1 and 2,
# c ∈ {0, 0.02}; tasks digit / color / parity, as in the paper. Reference (seed 42, same protocol):
# c = 0: 85.97 / 94.04 / 89.21 ;  c = 0.02: 90.19 / 78.99 / 92.56.
# Reservoir, features (max current per 500-ns bin, 784 × 20), reduced protocol (20k / 4k / 10k) and the
# ridge readout are identical to coupling_sweep_kaggle.py (S_env fixed at 0.92 Sth, S_couple = c·Sth, σ = 0).
# Inputs : model.py. Internet ON (MNIST). GPU T4.
# Outputs: /kaggle/working/color_seeds/<job>.json (skipped if present) + summary.
# Runtime: ~12 min per reservoir job (3 min simulation + 9 min readout) → 4 jobs ≈ 50 min.
# HOW TO RUN: SMOKE = True (~5 min) → send output; then SMOKE = False, Save & Run All; send the summary output.
# =============================================================================
import os, sys, gc, json, time, importlib, numpy as np, torch
from scipy.special import expit
from torchvision import datasets

SMOKE = True
CFG = dict(dt=10, t_max=10_000, T_base=325, R0=12.0, cth=0.15, couple=0.02, c0=1.0, Vmin=10.5, Vmax=12.2,
           nb=20, n_train=20_000, n_val=4_000, n_test=10_000, split_seed=42, batch=500)
JOBS = [('seed1', 1, c) for c in (0.020, 0.000)] + [('seed2', 2, c) for c in (0.020, 0.000)]
if SMOKE:
    CFG.update(n_train=300, n_val=100, n_test=200, batch=100, nb=4)            # nb = 4 only for speed
    JOBS = [('seed1', 1, 0.020)]
OUT = '/kaggle/working/color_seeds' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
assert model.VO2.reversal.__name__ == 'reversal'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())

# ---------------- data ----------------
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
LPAL = P @ np.array([0.299, 0.587, 0.114], np.float32)
mn_tr = datasets.MNIST('/kaggle/working/data', train=True, download=True)
mn_te = datasets.MNIST('/kaggle/working/data', train=False, download=True)
nTR, nTE = CFG['n_train'], CFG['n_test']
G_tr = mn_tr.data[:nTR].numpy().reshape(nTR, -1).astype(np.float32) / 255
G_te = mn_te.data[:nTE].numpy().reshape(nTE, -1).astype(np.float32) / 255
DIG_tr, DIG_te = mn_tr.targets[:nTR].numpy(), mn_te.targets[:nTE].numpy()
is_val = np.zeros(nTR, bool)
is_val[np.random.RandomState(CFG['split_seed']).permutation(nTR)[:CFG['n_val']]] = True
fit = ~is_val

def dataset(kind, seed):
    """Returns V_tr, V_te, labels (train, test) and the task spec."""
    y_tr = {'digit': DIG_tr, 'parity': DIG_tr % 2}; y_te = {'digit': DIG_te, 'parity': DIG_te % 2}
    np.random.seed(seed); yc = np.random.randint(0, 10, 60000); yct = np.random.randint(0, 10, 10000)
    y_tr['color'], y_te['color'] = yc[:nTR], yct[:nTE]
    Ltr, Lte = LPAL[y_tr['color']], LPAL[y_te['color']]
    tasks = {'digit': ('cls', 10), 'color': ('cls', 10), 'parity': ('cls', 2)}
    V = lambda G, L: (CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G * L[:, None]).astype(np.float32)
    return V(G_tr, Ltr), V(G_te, Lte), y_tr, y_te, tasks

# ---------------- reservoir (identical to coupling_sweep_kaggle.py) ----------------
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
    n, B = len(V), CFG['batch']; X = np.zeros((n, 784 * CFG['nb']), np.float32)
    c = make_reservoir(cval, B)
    for i0 in range(0, n, B):
        i1 = min(i0 + B, n); Vb = V[i0:i1]
        if i1 - i0 < B: Vb = np.vstack([Vb, np.full((B - (i1 - i0), 784), CFG['Vmin'], np.float32)])
        with torch.device(DEV):
            reset_vo2(c); c.set_input(V=torch.as_tensor(Vb))
            y = torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)
            feat = torch.full((B, 784, CFG['nb']), -float('inf'))
            for i in range(NS):
                dy = c.step(0, y); b = i // SPB
                feat[:, :, b] = torch.maximum(feat[:, :, b], c.IR); y = y + dy * CFG['dt']
        X[i0:i1] = feat.reshape(B, -1).cpu().numpy()[:i1 - i0]
    del c; torch.cuda.empty_cache() if DEV == 'cuda' else None
    assert np.isfinite(X).all()
    return X

# ---------------- ridge readout: P5, extended to a regression target ----------------
ALPHAS = 10.0 ** np.arange(-6, 6.01, 0.5)
def readout(Xtr, Xte, y_tr, y_te, tasks):
    cols, k = {}, 0
    for t, (_, m) in tasks.items(): cols[t] = slice(k, k + m); k += m
    Y = np.zeros((nTR, k))
    for t, (typ, m) in tasks.items():
        if typ == 'cls': Y[:, cols[t]] = -1; Y[np.arange(nTR), cols[t].start + y_tr[t]] = 1
        else: Y[:, cols[t].start] = y_tr[t]
    mu = Xtr[fit].mean(0, dtype=np.float64); sd = Xtr[fit].std(0, dtype=np.float64)
    const = sd < 1e-6; sd[const] = 1.0
    std = lambda X: torch.from_numpy(np.where(const, 0.0, (X - mu) / sd))
    Zf, Zv, Zt = std(Xtr[fit]), std(Xtr[is_val]), std(Xte)
    Y = torch.from_numpy(Y); Yf, Yv = Y[torch.from_numpy(fit)], Y[torch.from_numpy(is_val)]
    nf = len(Zf); mf, yf = Zf.mean(0), Yf.mean(0)
    Gf = Zf.T @ Zf; Gv = Zv.T @ Zv; ZYf = Zf.T @ Yf; ZYv = Zv.T @ Yv
    lam, Q = torch.linalg.eigh(Gf - nf * torch.outer(mf, mf)); lam = lam.clamp(min=0)
    Pm = Q.T @ (ZYf - nf * torch.outer(mf, yf)); A = (Zv - mf) @ Q; del Q
    score = {t: [] for t in tasks}                                   # higher is better (acc, or −RMSE)
    for a in ALPHAS:
        S = (A @ (Pm / (lam + a)[:, None]) + yf).numpy()
        for t, (typ, _) in tasks.items():
            if typ == 'cls': score[t].append(float((S[:, cols[t]].argmax(1) == y_tr[t][is_val]).mean()))
            else: score[t].append(-float(np.sqrt(np.mean((S[:, cols[t].start] - y_tr[t][is_val]) ** 2))))
    del A, Pm, lam
    best = {t: float(ALPHAS[int(np.argmax(score[t]))]) for t in tasks}
    n = nTR; m = (Zf.sum(0) + Zv.sum(0)) / n; ym = Y.mean(0)
    Gc = Gf + Gv - n * torch.outer(m, m); ZYc = ZYf + ZYv - n * torch.outer(m, ym); del Gf, Gv
    Id = torch.eye(Gc.shape[0], dtype=torch.float64); res = {}
    for t, (typ, _) in tasks.items():
        Lc, info = torch.linalg.cholesky_ex(Gc + best[t] * Id)
        W = torch.cholesky_solve(ZYc[:, cols[t]], Lc) if int(info) == 0 else \
            torch.linalg.lstsq(Gc + best[t] * Id, ZYc[:, cols[t]]).solution
        S = ((Zt - m) @ W + ym[cols[t]]).numpy(); del Lc, W
        if typ == 'cls': res[t] = float((S.argmax(1) == y_te[t]).mean())
        else:
            err = S[:, 0] - y_te[t]
            res[t + '_rmse_L'] = float(np.sqrt(np.mean(err ** 2)))
            res[t + '_rmse_mV'] = 1700.0 * res[t + '_rmse_L']                  # 1.7 V × ΔL, at full intensity
            res[t + '_r2'] = float(1 - np.mean(err ** 2) / np.var(y_te[t]))
    del Gc, ZYc, Id, Zf, Zv, Zt; gc.collect()
    return dict(test=res, alpha=best, alpha_at_grid_edge=[t for t in tasks if best[t] in (ALPHAS[0], ALPHAS[-1])],
                val_score=score, n_masked=int(const.sum()))

def show(name, r):
    t = r['test']
    s = ' | '.join(f'{k} {100*v:6.2f}' if not k.startswith('lum') else
                   (f'{k} {v:6.1f}' if k.endswith('mV') else f'{k} {v:.4f}') for k, v in t.items())
    print(f'{name:22s}: {s}' + (f'  ⚠ α at grid edge {r["alpha_at_grid_edge"]}' if r['alpha_at_grid_edge'] else ''),
          flush=True)

# ---------------- reservoir jobs ----------------
for kind, seed, cval in JOBS:
    name = f'{kind}_c{cval:.3f}'; p = f'{OUT}/{name}.json'
    if os.path.exists(p): show(name, json.load(open(p))); continue
    t0 = time.time()
    Vtr, Vte, ytr, yte, tasks = dataset(kind, seed)
    Xtr = extract(cval, Vtr); Xte = extract(cval, Vte); t_sim = (time.time() - t0) / 60
    r = readout(Xtr, Xte, ytr, yte, tasks)
    r.update(name=name, kind=kind, color_seed=seed, couple=cval,
             protocol=dict(**CFG, smoke=SMOKE, readout='P5 ridge; α by val accuracy'),
             minutes=dict(sim=t_sim, total=(time.time() - t0) / 60))
    json.dump(r, open(p, 'w'), indent=1); show(name, r)
    del Xtr, Xte; gc.collect()

# ---------------- summary ----------------
print('\n========== SUMMARY (reduced protocol, σ = 0) ==========')
print('E11 color seeds (digit / color / parity, %); seed 42 in the paper: c=0 85.97/94.04/89.21, c=0.02 90.19/78.99/92.56')
for s in (1, 2):
    for c in (0.000, 0.020):
        p = f'{OUT}/seed{s}_c{c:.3f}.json'
        if os.path.exists(p):
            t = json.load(open(p))['test']; print(f'  seed {s}, c = {c:.3f}: {100*t["digit"]:.2f} / {100*t["color"]:.2f} / {100*t["parity"]:.2f}')
