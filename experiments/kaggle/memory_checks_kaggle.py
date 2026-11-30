# =============================================================================
# Memory checks for the revision (review items M3 and M5) — STANDALONE Kaggle cell
#
# PART = 'mc'          M3 + M5 for the memory function (one notebook, ~45 min):
#   (a) Echo-state test: three copies of the array get the SAME input sequence after different
#       histories (copy A: 200 random inputs before; copy B: 200 OTHER random inputs before;
#       copy C: fresh initial state). If the array has the fading-memory (echo-state) property, the
#       three copies converge. Run for c = 0.02, c = 0 and C0 × 0.5 at T_step = 1 µs.
#   (b) Three seeds (input sequence + mask) for the memory function of Fig. 7(a): default, reset,
#       uncoupled, C0 × 0.5, T_step = 2 µs. Seed 0 is the run in the paper (reproduction check).
#   (c) Noise floor of C(d): the same readout "reconstructs" FUTURE inputs u(k+d), d = 1…20. The
#       inputs are i.i.d., so any value above zero is a finite-sample floor. MC is reported both with
#       the fixed 0.05 cutoff and with the measured floor as cutoff.
# PART = 'sinesquare' | 'narma2' | 'mackeyglass'   M5 for the temporal tasks (one notebook each, ≤ 1 h):
#   three seeds (input sequence + mask; for Mackey–Glass, three consecutive segments of the series)
#   for the array with and without reset (+ uncoupled for sinesquare and narma2), and the
#   memory-matched baselines (delay line of length two, linear and quadratic; persistence).
#   Seed 0 is the run in the paper (reproduction check).
#
# The three seeds run as a batch of three independent arrays (no extra wall time on CPU).
# Model settings as in the paper (dt = 10 ns, σ = 0, original reversal rule, S_env = 0.92 Sth fixed).
# RUN: Kaggle, accelerator NONE (CPU), input: model.py. Four notebooks in parallel, one PART each.
#   SMOKE = True first (~2 min, send the output), then SMOKE = False and "Save & Run All".
# OUTPUT: /kaggle/working/memory_checks_<PART>/  (one JSON per condition + summary)
# =============================================================================
import os, sys, json, time, importlib, numpy as np, torch

SMOKE = True
PART = 'mc'                      # 'mc' | 'sinesquare' | 'narma2' | 'mackeyglass'

SEEDS = [(0, 1), (10, 11), (20, 21)]          # (input_seed, mask_seed); (0, 1) = the paper's run
CFG = dict(dt=10, T_base=325, R0=12.0, cth=0.15, couple_default=0.02, Vmin=10.5, Vmax=12.2,
           n_wash=200, n_train=3000, n_test=1000, d_max=40, d_future=20, val_frac=0.2,
           esp_prefix=200, esp_common=400)
ALPHAS = np.logspace(-4, 6, 21)
# (name, T_step µs, c, C0 factor, reset before every input)
MC_SET = [('T1.0_c0.02_C1.0', 1.0, 0.02, 1.0, False), ('T1.0_c0.02_C1.0_reset', 1.0, 0.02, 1.0, True),
          ('T1.0_c0.00_C1.0', 1.0, 0.00, 1.0, False), ('T1.0_c0.02_C0.5', 1.0, 0.02, 0.5, False),
          ('T2.0_c0.02_C1.0', 2.0, 0.02, 1.0, False)]
ESP_SET = [('T1.0_c0.02_C1.0', 1.0, 0.02, 1.0), ('T1.0_c0.00_C1.0', 1.0, 0.00, 1.0), ('T1.0_c0.02_C0.5', 1.0, 0.02, 0.5)]
TT_SET = [('T2.0_c0.02_C1.0', 2.0, 0.02, 1.0, False), ('T2.0_c0.02_C1.0_reset', 2.0, 0.02, 1.0, True),
          ('T2.0_c0.00_C1.0', 2.0, 0.00, 1.0, False)]
if PART == 'mackeyglass': TT_SET = TT_SET[:2]
# values of the paper's run (seed 0), for the reproduction check
REF_MC = {'T1.0_c0.02_C1.0': (0.855, 0.596, 1.12), 'T1.0_c0.02_C1.0_reset': (1.0, 0.001, 0.0),
          'T1.0_c0.00_C1.0': (0.34, 0.031, 0.67), 'T1.0_c0.02_C0.5': (0.87, 0.154, 0.15),
          'T2.0_c0.02_C1.0': (0.994, 0.926, 1.26)}                 # C(0), C(1), MC (cutoff 0.05)
REF_TT = {('mackeyglass', 'T2.0_c0.02_C1.0'): 0.071, ('mackeyglass', 'T2.0_c0.02_C1.0_reset'): 0.178,
          ('narma2', 'T2.0_c0.02_C1.0'): 0.214, ('narma2', 'T2.0_c0.02_C1.0_reset'): 0.313,
          ('narma2', 'T2.0_c0.00_C1.0'): 0.534, ('sinesquare', 'T2.0_c0.02_C1.0'): 18.7,
          ('sinesquare', 'T2.0_c0.02_C1.0_reset'): 13.6, ('sinesquare', 'T2.0_c0.00_C1.0'): 26.1}
if SMOKE:
    CFG.update(n_wash=30, n_train=300, n_test=100, d_max=10, d_future=5, esp_prefix=20, esp_common=30)
    MC_SET, ESP_SET, TT_SET = MC_SET[:2], ESP_SET[:1], TT_SET[:2]
OUT = f'/kaggle/working/memory_checks_{PART}' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

# ---------------- model.py ----------------
def find(fname):
    for base in ('/kaggle/working', '/kaggle/input', os.getcwd()):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
assert model.VO2.reversal.__name__ == 'reversal'
DEV = 'cpu'; torch.set_grad_enabled(False)
print('PART:', PART, '| SMOKE' if SMOKE else '| full run', flush=True)
S_ENV_DEFAULT = 1 - 4 * CFG['couple_default']

def reset_vo2(c):
    v = c.VO2; T0 = torch.full((v.N,), CFG['T_base'] - 0.1)
    v.delta = torch.ones(v.N); v.reversed = torch.zeros(v.N)
    v.gr = v.g_major(T0); v.Tr = T0.clone(); v.Tpr = v.Tpr_func(); v.T_last = T0.clone()

def make_array(B, cval, c0):
    c = model.Circuit2D(B, 28, 28, 0.0, CFG['R0'], 0.0, CFG['cth'], CFG['couple_default'], 1.0, CFG['T_base'])
    c.C0 = c.C0 * c0; c.R0C0 = c.R0 * c.C0; c.S_couple = cval * c.Sth
    assert abs(c.S_env - S_ENV_DEFAULT * c.Sth) < 1e-12
    return c

def init_state(B):
    return torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)

def run_batch(c, U, M, t_step_us, reset_each, keep_T=False):
    """U (B, n) inputs in [0, 1], M (B, 784) masks. Returns features (B, n, 1568) [and T at step ends]."""
    B, n = U.shape; spi = int(round(t_step_us * 1000 / CFG['dt'])); dV = CFG['Vmax'] - CFG['Vmin']
    Mt = torch.as_tensor(M, dtype=torch.float32)
    X = np.zeros((B, n, 1568), np.float32); TT = np.zeros((B, n, 784), np.float32) if keep_T else None
    reset_vo2(c); y = init_state(B); t0 = time.time()
    for k in range(n):
        if reset_each: reset_vo2(c); y = init_state(B)
        c.set_input(V=CFG['Vmin'] + dV * Mt * torch.as_tensor(U[:, k:k + 1], dtype=torch.float32))
        imax = torch.full((B, 784), -float('inf')); isum = torch.zeros(B, 784)
        for _ in range(spi):
            dy = c.step(0, y); imax = torch.maximum(imax, c.IR); isum += c.IR; y = y + dy * CFG['dt']
        X[:, k, :784] = imax.numpy(); X[:, k, 784:] = (isum / spi).numpy()
        if keep_T: TT[:, k] = y[:, 1].numpy()
        if k == 49 or (k + 1) % 1000 == 0:
            el = time.time() - t0
            print(f'    input {k + 1}/{n} | {el / 60:.1f} min | ~{el / (k + 1) * (n - k - 1) / 60:.0f} min left', flush=True)
    assert np.isfinite(X).all()
    return (X, TT) if keep_T else X

# ---------------- ridge helpers ----------------
def blocks():
    W, NT, NE = CFG['n_wash'], CFG['n_train'], CFG['n_test']
    tr = np.arange(W, W + NT); te = np.arange(W + NT, W + NT + NE); nv = int(round(CFG['val_frac'] * NT))
    return tr, tr[:NT - nv], tr[NT - nv:], te

class Ridge:
    """Standardise on the fit block, eigendecompose once; α per target on validation, refit on train."""
    def __init__(self, X):
        self.tr, self.fit, self.val, self.te = blocks()
        X = X.astype(np.float64); mu = X[self.fit].mean(0); sd = X[self.fit].std(0); keep = sd > 1e-9
        self.Z = (X[:, keep] - mu[keep]) / sd[keep]; self.nf = int(keep.sum())
        self.p_fit = self._prep(self.fit); self.p_tr = self._prep(self.tr)
    def _prep(self, rows):
        A = self.Z[rows]; m = A.mean(0); Ac = A - m; lam, Q = np.linalg.eigh(Ac.T @ Ac)
        return m, Q, np.clip(lam, 0, None), Ac
    def run(self, t, score, maximize):
        m, Q, lam, Ac = self.p_fit; yf = t[self.fit]; P = Q.T @ (Ac.T @ (yf - yf.mean())); Bv = (self.Z[self.val] - m) @ Q
        vs = [score(Bv @ (P / (lam + a)) + yf.mean(), t[self.val]) for a in ALPHAS]
        ia = int(np.argmax(vs) if maximize else np.argmin(vs)); a = ALPHAS[ia]
        m, Q, lam, Ac = self.p_tr; yt = t[self.tr]; P = Q.T @ (Ac.T @ (yt - yt.mean()))
        pred = ((self.Z[self.te] - m) @ Q) @ (P / (lam + a)) + yt.mean()
        return score(pred, t[self.te]), float(a), ia in (0, len(ALPHAS) - 1)

def r2(p, t):
    return 0.0 if np.std(p) < 1e-12 or np.std(t) < 1e-12 else float(np.corrcoef(p, t)[0, 1] ** 2)

def mstats(v):
    v = np.asarray(v, float); return dict(values=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0)

# =============================================================================
if PART == 'mc':
    # ---------- (a) echo-state test ----------
    esp_res = {}
    for name, t_step, cval, c0 in ESP_SET:
        path = f'{OUT}/esp_{name}.json'
        if os.path.exists(path): esp_res[name] = json.load(open(path)); print(f'✓ esp {name} done — skip'); continue
        print(f'\n===== echo-state test {name} =====', flush=True)
        P_, C_ = CFG['esp_prefix'], CFG['esp_common']
        rs = np.random.RandomState(99); common = rs.uniform(0, 1, C_)
        pa, pb = rs.uniform(0, 1, P_), rs.uniform(0, 1, P_)
        mask = np.random.RandomState(1).uniform(0, 1, 784)
        c = make_array(2, cval, c0)                                 # copies A and B: different histories
        U = np.stack([np.r_[pa, common], np.r_[pb, common]])
        X, TT = run_batch(c, U, np.stack([mask, mask]), t_step, False, keep_T=True)
        c1 = make_array(1, cval, c0)                                # copy C: fresh state at the common start
        Xc, Tc = run_batch(c1, common[None], mask[None], t_step, False, keep_T=True)
        XA, XB, XC = X[0, P_:], X[1, P_:], Xc[0]; TA, TB, TC = TT[0, P_:], TT[1, P_:], Tc[0]
        rel = lambda a, b: np.linalg.norm(a - b, axis=1) / (0.5 * (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)) + 1e-30)
        dAB, dAC = rel(XA, XB), rel(XA, XC); tAB, tAC = np.abs(TA - TB).max(1), np.abs(TA - TC).max(1)
        first_below = lambda d, thr: int(np.argmax(d < thr)) + 1 if (d < thr).any() else None
        marks = [m for m in (1, 2, 5, 10, 20, 50, 100, 200, 400) if m <= C_]
        r = dict(name=name, cond=dict(T_step_us=t_step, c=cval, c0=c0), prefix=P_, common=C_,
                 feat_rel_dist_AB=dAB.tolist(), feat_rel_dist_AC=dAC.tolist(), maxabs_dT_AB_K=tAB.tolist(),
                 maxabs_dT_AC_K=tAC.tolist(), steps_to_rel_below_1em3_AB=first_below(dAB, 1e-3),
                 steps_to_rel_below_1em3_AC=first_below(dAC, 1e-3),
                 tail_mean_rel_AB=float(dAB[-50:].mean()), tail_mean_rel_AC=float(dAC[-50:].mean()))
        json.dump(r, open(path, 'w')); esp_res[name] = r; del c, c1, X, Xc
        print('  rel. feature distance A–B at common step ' + ' | '.join(f'{m}: {dAB[m-1]:.1e}' for m in marks))
        print('  rel. feature distance A–C at common step ' + ' | '.join(f'{m}: {dAC[m-1]:.1e}' for m in marks))
        print(f'  max |ΔT| A–B at the end: {tAB[-1]:.2e} K | steps to rel < 1e-3: A–B {r["steps_to_rel_below_1em3_AB"]}, '
              f'A–C {r["steps_to_rel_below_1em3_AC"]}', flush=True)

    # ---------- (b) + (c) memory function, three seeds, with noise floor ----------
    N_ALL = CFG['n_wash'] + CFG['n_train'] + CFG['n_test']
    U = np.stack([np.random.RandomState(s).uniform(0, 1, N_ALL) for s, _ in SEEDS])
    M = np.stack([np.random.RandomState(m).uniform(0, 1, 784) for _, m in SEEDS])
    leg = lambda z, deg: z if deg == 1 else 0.5 * (3 * z ** 2 - 1)
    mc_res = {}
    for name, t_step, cval, c0, reset_each in MC_SET:
        path = f'{OUT}/mc_{name}.json'
        if os.path.exists(path): mc_res[name] = json.load(open(path)); print(f'✓ mc {name} done — skip'); continue
        print(f'\n===== memory function {name} (3 seeds) =====', flush=True); t0 = time.time()
        X = run_batch(make_array(len(SEEDS), cval, c0), U, M, t_step, reset_each)
        per = []
        for s in range(len(SEEDS)):
            R = Ridge(X[s]); z = 2 * U[s].astype(np.float64) - 1; out = {}
            for deg in (1, 2):
                out[f'deg{deg}'] = [R.run(leg(np.roll(z, d), deg), r2, True)[0] for d in range(CFG['d_max'] + 1)]
            out['future'] = [R.run(np.roll(z, -d), r2, True)[0] for d in range(1, CFG['d_future'] + 1)]
            floor = max(out['future']); lin = out['deg1']
            out.update(C0=lin[0], C1=lin[1], MC_thr0p05=float(sum(v for v in lin[1:] if v >= 0.05)),
                       MC_thr_floor=float(sum(v for v in lin[1:] if v > floor)), floor_max=float(floor),
                       floor_mean=float(np.mean(out['future'])), quad_C1=out['deg2'][1],
                       tail_mean_d20_40=float(np.mean(lin[20:41])) if CFG['d_max'] >= 40 else None)
            per.append(out)
        r = dict(name=name, cond=dict(T_step_us=t_step, c=cval, c0=c0, reset_each_input=reset_each), seeds=SEEDS,
                 per_seed=per, minutes=(time.time() - t0) / 60,
                 **{k: mstats([p[k] for p in per]) for k in ('C0', 'C1', 'MC_thr0p05', 'MC_thr_floor', 'floor_max', 'quad_C1')})
        json.dump(r, open(path, 'w')); mc_res[name] = r; del X
        ref = REF_MC.get(name)
        print(f'  seed 0 (paper run): C(0) {per[0]["C0"]:.3f} C(1) {per[0]["C1"]:.3f} MC {per[0]["MC_thr0p05"]:.2f}'
              + (f'  | paper: {ref[0]:.3f} {ref[1]:.3f} {ref[2]:.2f}' if ref else ''))
        print(f'  3 seeds: MC(0.05) {r["MC_thr0p05"]["mean"]:.2f} ± {r["MC_thr0p05"]["sd"]:.2f} | '
              f'MC(floor) {r["MC_thr_floor"]["mean"]:.2f} ± {r["MC_thr_floor"]["sd"]:.2f} | C(1) {r["C1"]["mean"]:.2f} ± {r["C1"]["sd"]:.2f} | '
              f'floor (max over future d) {r["floor_max"]["mean"]:.3f} | quad C(1) {r["quad_C1"]["mean"]:.2f} | {r["minutes"]:.1f} min', flush=True)
    summary = dict(esp={k: {kk: v[kk] for kk in ('steps_to_rel_below_1em3_AB', 'steps_to_rel_below_1em3_AC',
                                                  'tail_mean_rel_AB', 'tail_mean_rel_AC')} for k, v in esp_res.items()},
                   mc={k: {kk: v[kk] for kk in ('C0', 'C1', 'MC_thr0p05', 'MC_thr_floor', 'floor_max', 'quad_C1')}
                       for k, v in mc_res.items()})

# =============================================================================
else:
    TASK = PART; N_ALL = CFG['n_wash'] + CFG['n_train'] + CFG['n_test']
    def make_sinesquare(n, seed):
        rs = np.random.RandomState(seed); k = np.arange(8)
        sine = 0.5 + 0.5 * np.sin(2 * np.pi * k / 8); square = np.r_[np.ones(4), np.zeros(4)]; x, lab = [], []
        while len(x) < n:
            s = rs.rand() < 0.5; x.extend(sine if s else square); lab.extend([1.0 if s else 0.0] * 8)
        return np.array(x[:n]), np.array(lab[:n])
    def make_narma2(n, seed):
        u = np.random.RandomState(seed).uniform(0, 0.5, n); y = np.zeros(n + 1)
        for k in range(1, n): y[k + 1] = 0.4 * y[k] + 0.4 * y[k] * y[k - 1] + 0.6 * u[k] ** 3 + 0.1
        return u / 0.5, y[1:n + 1]
    def make_mackeyglass(n, sample=3, tau=17, h=0.1, transient=1000):
        lag = int(round(tau / h)); per = int(round(sample / h)); total = int(round(transient / h)) + (n + 2) * per
        x = np.full(total + lag, 1.2)
        for i in range(lag, total + lag - 1):
            xd = x[i - lag]; x[i + 1] = x[i] + h * (0.2 * xd / (1 + xd ** 10) - 0.1 * x[i])
        ser = x[lag + int(round(transient / h))::per][:n + 1]; ser = (ser - ser.min()) / (ser.max() - ser.min())
        return ser[:n], ser[1:n + 1]
    def inputs(k, seed):
        if TASK == 'sinesquare': return make_sinesquare(N_ALL, seed)
        if TASK == 'narma2': return make_narma2(N_ALL, seed)
        return make_mackeyglass(N_ALL, transient=1000 + 3 * N_ALL * k)   # seed k = k-th segment; k = 0 is the paper's
    XT = [inputs(k, s) for k, (s, _) in enumerate(SEEDS)]
    U = np.stack([x for x, _ in XT]); TGT = [t for _, t in XT]
    M = np.stack([np.random.RandomState(m).uniform(0, 1, 784) for _, m in SEEDS])
    if TASK == 'sinesquare': score = lambda p, t: float(100 * np.mean((p > 0.5) != (t > 0.5))); metric = 'error rate %'
    else: score = lambda p, t: float(np.mean((p - t) ** 2) / np.var(t)); metric = 'NMSE'
    def delay_line(x, D, quad=False):
        cols = [np.roll(x, d) for d in range(D)]
        if quad: cols += [cols[i] * cols[j] for i in range(D) for j in range(i, D)]
        return np.stack(cols, 1)
    base = {'delay_line_2_linear': [], 'delay_line_2_quadratic': []}
    if TASK == 'mackeyglass': base['persistence'] = []
    for s in range(len(SEEDS)):
        x, t = U[s], TGT[s]
        base['delay_line_2_linear'].append(Ridge(delay_line(x, 2)).run(t, score, False)[0])
        base['delay_line_2_quadratic'].append(Ridge(delay_line(x, 2, True)).run(t, score, False)[0])
        if TASK == 'mackeyglass': te = blocks()[3]; base['persistence'].append(score(x[te], t[te]))
    base = {k: mstats(v) for k, v in base.items()}
    print(f'##### {TASK} ({metric}) baselines, 3 seeds: ' +
          ' | '.join(f'{k} {v["mean"]:.4g} ± {v["sd"]:.2g}' for k, v in base.items()), flush=True)
    json.dump(base, open(f'{OUT}/baselines.json', 'w'))
    tt_res = {}
    for name, t_step, cval, c0, reset_each in TT_SET:
        path = f'{OUT}/{TASK}_{name}.json'
        if os.path.exists(path): tt_res[name] = json.load(open(path)); print(f'✓ {name} done — skip'); continue
        print(f'\n===== {TASK} | {name} (3 seeds) =====', flush=True); t0 = time.time()
        X = run_batch(make_array(len(SEEDS), cval, c0), U, M, t_step, reset_each)
        vals = [Ridge(X[s]).run(TGT[s], score, False)[0] for s in range(len(SEEDS))]
        r = dict(task=TASK, name=name, metric=metric, cond=dict(T_step_us=t_step, c=cval, c0=c0, reset_each_input=reset_each),
                 seeds=SEEDS, test=mstats(vals), minutes=(time.time() - t0) / 60)
        json.dump(r, open(path, 'w')); tt_res[name] = r; del X
        ref = REF_TT.get((TASK, name))
        print(f'  {metric}: seeds {", ".join(f"{v:.4g}" for v in vals)} → {r["test"]["mean"]:.4g} ± {r["test"]["sd"]:.2g}'
              + (f'  | paper (seed 0): {ref}' if ref is not None else '') + f' | {r["minutes"]:.1f} min', flush=True)
    summary = dict(task=TASK, metric=metric, baselines=base, runs={k: v['test'] for k, v in tt_res.items()})

json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n✓ saved', OUT, '— send me this output and the JSON files.')
