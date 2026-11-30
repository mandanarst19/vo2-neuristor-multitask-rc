# =============================================================================
# TUNED BASELINES B (random tanh) and D (per-pixel sigmoids), 60k
# Paper → new key in paper1_data.json: tuned_baselines_60k
# =============================================================================
# The reservoir runs at an operating point tuned in Zhang et al.; the baselines of R3 used fixed
# hyperparameters and one random seed. Here the main hyperparameters of B and D are selected on the SAME
# validation split as the readouts (main protocol: 50k fit / 10k val, test never used for selection):
#   B  random tanh : input gain g (W ~ N(0, (g/√784)²)) × bias s.d. s           → 5 × 6 = 30 configs
#   D  per-pixel σ : sigmoid width w × threshold placement (3 rules)             → 7 × 3 = 21 configs
# Same P5 ridge as the reservoir (code copied verbatim from R3), α per task on validation.
# Selection is reported two ways (both from validation accuracy only):
#   per-task : best config for each task separately (strongest possible baseline)
#   shared   : one config for all three tasks (max mean validation accuracy), as for the reservoir
# Seeds: B is re-run with 5 weight seeds (1234 = original + 1, 2, 3, 4) at every selected config → mean ± s.d.
#        D has no random element (deterministic), as the σ = 0 reservoir.
# Logistic: colour readout on the D config selected for colour (C grid extended automatically at an edge).
# The original configs (B: g = 1, s = 1; D: uniform_full, w = 42.5 mV) are in the grids → reproduction check.
#
# Runtime (T4): ~5 min per config → B ≈ 1.7 h, D ≈ 1.8 h, seeds ≈ 0.5–1.3 h, logistic ≈ 2–4 h.
# Run the PARTS in separate sessions if needed. Results are saved after EVERY config, and a re-run
# skips everything already in the JSON (crash-safe; keep /kaggle/working between sessions or
# re-upload tuned_baselines.json as an input).
# Inputs: paper1_data.json. model.py is NOT needed. GPU recommended (ridge in float64).
# =============================================================================
SMOKE = True
PARTS = ['B', 'D', 'seeds', 'logistic']          # e.g. ['B'] in session 1, ['D'] in session 2, ...
RESUME_FILE = ''   # full path of the tuned_baselines*.json to continue from (empty = search /kaggle/input for one)
CFG = dict(Vmin=10.5, Vmax=12.2, nb=20, n_train=60_000, n_val=10_000, n_test=10_000, split_seed=42)
if SMOKE: CFG.update(n_train=3000, n_val=1000, n_test=1000)
OUT = '/kaggle/working/tuned_baselines' + ('_smoke' if SMOKE else '')
import os, sys, gc, json, time, warnings, numpy as np, torch
os.makedirs(OUT, exist_ok=True)
from torchvision import datasets

def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())
print('device:', DEV)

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
def labels(yd, yc): return {'digit': yd, 'color': yc, 'parity': yd % 2}
print('✓ dataset verified')

# ---------------- P5 ridge (one Gram, any feature subset) — copied verbatim from R3 ----------------
TASKS = {'digit': 10, 'color': 10, 'parity': 2}
COLS, K_ = {}, 0
for t, m in TASKS.items(): COLS[t] = slice(K_, K_ + m); K_ += m
ALPHAS = 10.0 ** np.arange(-6, 6.01, 0.5)
RDEV = DEV                                   # Gram/solves in float64 on the GPU (T4: ~16 GB)

def onehot(y):
    Y = -np.ones((len(y['digit']), K_)); r = np.arange(len(Y))
    Y[r, y['digit']] = 1; Y[r, 10 + y['color']] = 1; Y[r, 20 + y['parity']] = 1
    return Y

class Ridge:
    """Standardise with fit-split stats (sd < 1e-6 masked), accumulate fit/val Grams once,
    then solve any window by sub-indexing. α per task on validation, refit on fit+val."""
    def __init__(self, Xtr, ytr, Xte, n_val, chunk=2000):
        n, d = Xtr.shape; f64 = torch.float64
        self.is_val = np.zeros(n, bool)
        self.is_val[np.random.RandomState(CFG['split_seed']).permutation(n)[:n_val]] = True
        s = np.zeros(d); ss = np.zeros(d)
        for i in range(0, n, chunk):
            x = np.asarray(Xtr[i:i + chunk], np.float64)[~self.is_val[i:i + chunk]]; s += x.sum(0); ss += (x ** 2).sum(0)
        nf = int((~self.is_val).sum()); mu = s / nf; sd = np.sqrt(np.maximum(ss / nf - mu ** 2, 0))
        self.const = sd < 1e-6; sd[self.const] = 1.0
        mu_t, sd_t = torch.tensor(mu, dtype=f64, device=RDEV), torch.tensor(sd, dtype=f64, device=RDEV)
        keep = torch.tensor(~self.const, dtype=f64, device=RDEV)
        self.stdz = lambda x: ((torch.tensor(np.asarray(x, np.float64), dtype=f64, device=RDEV) - mu_t) / sd_t) * keep
        Y = onehot(ytr); self.ytr = ytr
        self.G = {p: torch.zeros(d, d, dtype=f64, device=RDEV) for p in ('fit', 'val')}
        self.S = {p: torch.zeros(d, dtype=f64, device=RDEV) for p in ('fit', 'val')}
        self.ZY = {p: torch.zeros(d, K_, dtype=f64, device=RDEV) for p in ('fit', 'val')}
        self.SY = {p: torch.zeros(K_, dtype=f64, device=RDEV) for p in ('fit', 'val')}
        self.n = {'fit': 0, 'val': 0}
        self.Zval = np.zeros((n_val, d), np.float32); vp = 0
        for i in range(0, n, chunk):
            z = self.stdz(Xtr[i:i + chunk]); yb = torch.tensor(Y[i:i + chunk], dtype=f64, device=RDEV)
            mv = torch.tensor(self.is_val[i:i + chunk], device=RDEV)
            for p, m in (('fit', ~mv), ('val', mv)):
                zp, yp = z[m], yb[m]
                self.G[p] += zp.T @ zp; self.S[p] += zp.sum(0); self.ZY[p] += zp.T @ yp
                self.SY[p] += yp.sum(0); self.n[p] += int(m.sum())
            zv = z[mv].float().cpu().numpy(); self.Zval[vp:vp + len(zv)] = zv; vp += len(zv); del z
        self.Zte = np.concatenate([self.stdz(Xte[i:i + chunk]).float().cpu().numpy() for i in range(0, len(Xte), chunk)])
        self.yval = {t: ytr[t][self.is_val] for t in TASKS}

    @staticmethod
    def _solve(M, a, B_):
        M = M.clone(); M.diagonal().add_(a)
        L_, info = torch.linalg.cholesky_ex(M)
        if int(info) == 0: X_ = torch.cholesky_solve(B_, L_)
        else: X_ = torch.linalg.solve(M, B_)
        del M, L_; return X_

    def window(self, idx):
        f64 = torch.float64; it = torch.tensor(idx, device=RDEV); nf = self.n['fit']
        full = len(idx) == self.G['fit'].shape[0]
        sub = lambda G: G.clone() if full else G[it[:, None], it]           # in-place below: memory-safe at 15,680
        mf = self.S['fit'][it] / nf; yf = self.SY['fit'] / nf
        Gc = sub(self.G['fit']); Gc.addr_(mf, mf, alpha=-nf)
        ZYc = self.ZY['fit'][it] - nf * torch.outer(mf, yf)
        Zv = torch.tensor(self.Zval[:, idx], dtype=f64, device=RDEV) - mf
        va = {t: [] for t in TASKS}
        if len(idx) <= 6000:                                    # eigh once, all α
            lam, Q = torch.linalg.eigh(Gc); lam = lam.clamp(min=0); Pm = Q.T @ ZYc; A = Zv @ Q; del Q
            for a in ALPHAS:
                Sc = A @ (Pm / (lam + a)[:, None]) + yf
                for t in TASKS: va[t].append(float((Sc[:, COLS[t]].argmax(1).cpu().numpy() == self.yval[t]).mean()))
            del A, Pm, lam
        else:                                                   # memory-safe: one Cholesky per α
            for a in ALPHAS:
                Sc = Zv @ self._solve(Gc, a, ZYc) + yf
                for t in TASKS: va[t].append(float((Sc[:, COLS[t]].argmax(1).cpu().numpy() == self.yval[t]).mean()))
        del Gc, ZYc, Zv
        best = {t: float(ALPHAS[int(np.argmax(va[t]))]) for t in TASKS}
        edge = [t for t in TASKS if best[t] in (ALPHAS[0], ALPHAS[-1])]
        nt = nf + self.n['val']; m_ = (self.S['fit'][it] + self.S['val'][it]) / nt; y_ = (self.SY['fit'] + self.SY['val']) / nt
        Gc = sub(self.G['fit']); Gc += sub(self.G['val']); Gc.addr_(m_, m_, alpha=-nt)
        ZYc = self.ZY['fit'][it] + self.ZY['val'][it] - nt * torch.outer(m_, y_)
        Zt = torch.tensor(self.Zte[:, idx], dtype=f64, device=RDEV) - m_; pred = {}
        for t in TASKS:
            W = self._solve(Gc, best[t], ZYc[:, COLS[t]]); pred[t] = (Zt @ W + y_[COLS[t]]).argmax(1).cpu().numpy(); del W
        del Gc, ZYc, Zt; torch.cuda.empty_cache() if DEV == 'cuda' else None
        return dict(alpha=best, alpha_at_grid_edge=edge, val_acc_curve=va), pred


# ===================== experiment =====================
nTR, nTE = CFG['n_train'], CFG['n_test']; N, F = 784, 784 * CFG['nb']
G_tr, G_te = G_all[:nTR], G_te_all[:nTE]
V_tr, V_te = volts(G_tr, YC_all[:nTR]), volts(G_te, YC_te_all[:nTE])
y_tr, y_te = labels(YD_all[:nTR], YC_all[:nTR]), labels(YD_te_all[:nTE], YC_te_all[:nTE])
is_val = np.zeros(nTR, bool); is_val[np.random.RandomState(CFG['split_seed']).permutation(nTR)[:CFG['n_val']]] = True
fit = ~is_val

# ---- B: random tanh features (definition of R3; g = 1, s = 1, seed 1234 is the original) ----
v_mu = V_tr[fit].mean(0); v_sd = V_tr[fit].std(0); v_sd[v_sd < 1e-12] = 1.0
def B_features(g, s, seed):
    rng = np.random.RandomState(seed)
    W = rng.normal(0.0, 1.0 / np.sqrt(N), size=(N, F)) * g      # same draw order as R3, then scaled
    b = rng.normal(0.0, 1.0, size=F) * s
    def make(V):
        X = np.empty((len(V), F), np.float32)
        for i0 in range(0, len(V), 5000): X[i0:i0 + 5000] = np.tanh(((V[i0:i0 + 5000] - v_mu) / v_sd) @ W + b)
        return X
    return make(V_tr), make(V_te)

# ---- D: per-pixel sigmoids, 20 thresholds per pixel ----
V_full = CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * L                   # full-intensity voltage per colour
ink_fit = V_tr[fit][G_tr[fit] > 0]                                        # ink-pixel voltages of the fit split
PLACEMENTS = {
    'uniform_full':   np.linspace(CFG['Vmin'], CFG['Vmax'], CFG['nb'] + 2)[1:-1],     # original (R3)
    'uniform_colour': np.linspace(V_full.min(), V_full.max(), CFG['nb']),             # range of full-intensity voltages
    'quantile_ink':   np.quantile(ink_fit, (np.arange(CFG['nb']) + 0.5) / CFG['nb']), # equal share of ink pixels
}
WIDTHS_mV = [2.5, 5.0, 10.0, 21.25, 42.5, 85.0, 170.0]                   # 42.5 mV = original
def D_features(place, w_mV):
    th = PLACEMENTS[place].astype(np.float32); w = np.float32(w_mV / 1000)
    def make(V):
        X = np.empty((len(V), N * CFG['nb']), np.float32)
        for i0 in range(0, len(V), 5000):
            z = np.clip((V[i0:i0 + 5000, :, None] - th) / w, -60, 60)
            X[i0:i0 + 5000] = (1.0 / (1.0 + np.exp(-z))).reshape(len(z), -1)
        return X
    return make(V_tr), make(V_te)

B_GRID = [(g, s) for g in (0.25, 0.5, 1.0, 2.0, 4.0) for s in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)]   # 4, 8 added: colour optimum was at s = 2 (grid edge)
D_GRID = [(p, w) for p in PLACEMENTS for w in WIDTHS_mV]
B_SEEDS = [1234, 1, 2, 3, 4]
if SMOKE:
    B_GRID, D_GRID, B_SEEDS = [(1.0, 1.0), (2.0, 0.5)], [('uniform_full', 42.5), ('quantile_ink', 5.0)], [1234, 1]

# ---- results file (resumable) ----
PATH = f'{OUT}/tuned_baselines.json'
import glob
if os.path.exists(PATH):
    RES = json.load(open(PATH)); print('resumed from', PATH)
else:
    if RESUME_FILE: cands = [RESUME_FILE]
    else: cands = sorted(glob.glob('/kaggle/input/**/tuned_baselines*.json', recursive=True))
    if len(cands) > 1:
        raise SystemExit('several result files found — set RESUME_FILE to the one to continue from:\n  ' + '\n  '.join(cands))
    RES = json.load(open(cands[0])) if cands else {}
    print('resumed from', cands[0] if cands else 'nothing (fresh start)')
if RES.get('protocol'):                                  # guard: never resume from a smoke file or another protocol
    pr = RES['protocol']
    assert pr.get('smoke') == SMOKE and pr.get('n_train') == CFG['n_train'] and pr.get('n_val') == CFG['n_val'], \
        (f"MISMATCH: the file has smoke={pr.get('smoke')}, n_train={pr.get('n_train')}, but this script has SMOKE={SMOKE}, "
         f"n_train={CFG['n_train']}. Set SMOKE = False at the top for the full run (or attach the matching file).")
print('already done: B', len(RES.get('B_search', {})), '| D', len(RES.get('D_search', {})), '| seeds', len(RES.get('B_seeds', {})),
      '| logistic', 'yes' if RES.get('D_logistic_colour', {}).get('test_acc') is not None else 'no', flush=True)
for k in ('B_search', 'D_search', 'B_seeds', 'selection', 'D_logistic_colour'): RES.setdefault(k, {})
RES['protocol'] = dict(CFG, smoke=SMOKE, alpha_grid=ALPHAS.tolist(), B_grid=B_GRID, D_grid=D_GRID,
                       D_placements={k: v.tolist() for k, v in PLACEMENTS.items()}, B_seeds=B_SEEDS)
save = lambda: json.dump(RES, open(PATH, 'w'), indent=1)

def run(make_feats):
    t0 = time.time(); Xtr, Xte = make_feats()
    R = Ridge(Xtr, y_tr, Xte, CFG['n_val']); r, pred = R.window(np.arange(Xtr.shape[1]))
    del R, Xtr, Xte; gc.collect(); torch.cuda.empty_cache() if DEV == 'cuda' else None
    r['val_best'] = {t: max(r['val_acc_curve'][t]) for t in TASKS}            # used for selection
    r['test_acc'] = {t: float((pred[t] == y_te[t]).mean()) for t in TASKS}    # never used for selection
    r['minutes'] = (time.time() - t0) / 60
    return r

def line(tag, r):
    v, a = r['val_best'], r['test_acc']
    return (f'{tag:28s} val ' + '/'.join(f'{100*v[t]:.2f}' for t in TASKS) + ' | test ' + '/'.join(f'{100*a[t]:.2f}' for t in TASKS)
            + f' | {r["minutes"]:.1f} min' + (f'  ⚠ α edge {r["alpha_at_grid_edge"]}' if r['alpha_at_grid_edge'] else ''))

def search(name, grid, make, key):
    for cfg in grid:
        k = key(cfg)
        if k in RES[name]: continue
        RES[name][k] = run(lambda: make(*cfg)); save(); print(line(k, RES[name][k]), flush=True)

def select(name):
    S = RES[name]; keys = list(S)
    per_task = {t: max(keys, key=lambda k: S[k]['val_best'][t]) for t in TASKS}
    shared = max(keys, key=lambda k: np.mean([S[k]['val_best'][t] for t in TASKS]))
    return dict(per_task=per_task, shared=shared)

bkey = lambda c: f'g{c[0]}_s{c[1]}'
dkey = lambda c: f'{c[0]}_w{c[1]}mV'
if 'B' in PARTS:
    print('\n=== B search (seed 1234) ==='); search('B_search', B_GRID, lambda g, s: B_features(g, s, 1234), bkey)
if 'D' in PARTS:
    print('\n=== D search ==='); search('D_search', D_GRID, D_features, dkey)

REF = J['baselines_60k']
def repro(name, k, ref):
    if SMOKE or k not in RES[name]: return
    a = RES[name][k]['test_acc']; ok = all(abs(a[t] - ref[t]) <= 0.006 for t in TASKS)
    print(f'  REPRODUCTION {k}: ' + '/'.join(f'{100*a[t]:.2f}' for t in TASKS) + ' | ref '
          + '/'.join(f'{100*ref[t]:.2f}' for t in TASKS) + (' → PASS' if ok else ' → DIFFERENT — send me the output'))
    RES[name][k]['reproduction_pass'] = ok
repro('B_search', 'g1.0_s1.0', REF['B_random_tanh_features']); repro('D_search', 'uniform_full_w42.5mV', REF['D_per_pixel_sigmoids'])

for name in ('B_search', 'D_search'):
    if RES[name]: RES['selection'][name] = select(name)
save()

if 'seeds' in PARTS and 'B_search' in RES['selection']:
    sel = RES['selection']['B_search']; cfgs = sorted(set(sel['per_task'].values()) | {sel['shared']})
    print('\n=== B seeds at selected configs:', cfgs, '===')
    for k in cfgs:
        g, s = (float(v) for v in k[1:].split('_s'))
        for seed in B_SEEDS:
            ks = f'{k}_seed{seed}'
            if ks in RES['B_seeds']: continue
            RES['B_seeds'][ks] = RES['B_search'][k] if seed == 1234 else run(lambda: B_features(g, s, seed))
            save(); print(line(ks, RES['B_seeds'][ks]), flush=True)

if 'logistic' in PARTS and 'D_search' in RES['selection'] and 'test_acc' not in RES['D_logistic_colour']:
    from sklearn.linear_model import LogisticRegression
    k = RES['selection']['D_search']['per_task']['color']; place, w = k.split('_w'); w = float(w[:-2])
    print(f'\n=== logistic colour readout on D config {k} ===', flush=True)
    # memory-lean: rows ordered fit-first, so the fit / val / all sets are views of ONE float64 array
    # (lbfgs converts to float64 anyway; this avoids a new 60k × 15,680 copy at every fit → kernel OOM)
    Xtr, Xte = D_features(place, w)
    mu = Xtr[fit].mean(0); sd = Xtr[fit].std(0); keep = sd >= 1e-6
    order = np.concatenate([np.where(fit)[0], np.where(is_val)[0]]); nf = int(fit.sum())
    Zall = np.empty((nTR, int(keep.sum())), np.float64)
    for i0 in range(0, nTR, 5000):
        rows = order[i0:i0 + 5000]; Zall[i0:i0 + len(rows)] = (Xtr[rows][:, keep] - mu[keep]) / sd[keep]
    Zte = ((Xte[:, keep] - mu[keep]) / sd[keep]).astype(np.float64)
    del Xtr, Xte; gc.collect(); yc = y_tr['color'][order]
    LR = RES['D_logistic_colour']; LR.setdefault('val_acc', {}); LR['config'] = k
    def val_of(C):
        if str(C) not in LR['val_acc']:
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = LogisticRegression(C=C, max_iter=2000).fit(Zall[:nf], yc[:nf])
            LR['val_acc'][str(C)] = float(m.score(Zall[nf:], yc[nf:])); del m; gc.collect(); save()
            print(f'  C={C:g}: val {100*LR["val_acc"][str(C)]:.2f}%  ({(time.time()-t0)/60:.0f} min)', flush=True)
        return LR['val_acc'][str(C)]
    grid = [0.01, 0.1, 1.0]
    for C in grid: val_of(C)
    for _ in range(3):                                   # extend the grid while the optimum is at an edge
        best = max(grid, key=val_of)
        if best == grid[0]: grid.insert(0, grid[0] / 10); val_of(grid[0])
        elif best == grid[-1]: grid.append(grid[-1] * 10); val_of(grid[-1])
        else: break
    best = max(grid, key=val_of); LR['C'] = best; LR['C_grid'] = grid; LR['C_at_grid_edge'] = best in (grid[0], grid[-1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        print(f'  final fit on all {nTR} training images, C = {best:g} ...', flush=True)
        m = LogisticRegression(C=best, max_iter=2000).fit(Zall, yc)
    LR['test_acc'] = float(m.score(Zte, y_te['color'])); save()
    print(f'  → C = {best:g}{" (EDGE)" if LR["C_at_grid_edge"] else ""}: colour test {100*LR["test_acc"]:.2f}%')

# ===================== summary =====================
print('\n================ SUMMARY (test accuracy %, selection on validation only) ================')
print('reference: reservoir σ=0 91.38/81.48/93.43 | uncoupled 86.87/96.24/89.34 | B orig 94.87/43.18/96.08 | D orig 86.40/88.28/89.19')
for name, lab in (('B_search', 'B random tanh'), ('D_search', 'D per-pixel sigmoid')):
    if name not in RES['selection']: continue
    sel = RES['selection'][name]; S = RES[name]
    print(f'{lab}  shared config {sel["shared"]}: ' + '/'.join(f'{100*S[sel["shared"]]["test_acc"][t]:.2f}' for t in TASKS))
    for t in TASKS:
        k = sel['per_task'][t]; msg = f'   best for {t:6s}: {k:24s} test {100*S[k]["test_acc"][t]:.2f}'
        if name == 'B_search':
            v = [RES['B_seeds'][f'{k}_seed{s}']['test_acc'][t] for s in B_SEEDS if f'{k}_seed{s}' in RES['B_seeds']]
            if len(v) > 1: msg += f'  | {len(v)} seeds: {100*np.mean(v):.2f} ± {100*np.std(v, ddof=1):.2f}'
        print(msg)
    if name == 'B_search':
        k = sel['shared']; v = {t: [RES['B_seeds'][f'{k}_seed{s}']['test_acc'][t] for s in B_SEEDS if f'{k}_seed{s}' in RES['B_seeds']] for t in TASKS}
        if len(v['digit']) > 1:
            print('   shared, seeds: ' + ' / '.join(f'{t} {100*np.mean(v[t]):.2f} ± {100*np.std(v[t], ddof=1):.2f}' for t in TASKS))
if 'test_acc' in RES['D_logistic_colour']:
    print(f'D logistic colour ({RES["D_logistic_colour"]["config"]}): {100*RES["D_logistic_colour"]["test_acc"]:.2f}%  (orig 92.19; reservoir 90.45; uncoupled 96.11)')
print(f'✓ saved {PATH}  → send me this file and the full printout')
