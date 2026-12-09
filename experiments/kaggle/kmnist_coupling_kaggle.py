# =============================================================================
# Colored KMNIST (Kuzushiji) — coupling control (c = 0 vs c = 0.02), σ = 0 — second dataset (paper section 3.4)
# =============================================================================
# KMNIST is a set of 28 × 28 images of handwritten cursive Japanese characters in ten classes.
# Same reservoir, color code, reduced protocol (20k / 4k / 10k) and P5 readout as coupling_sweep_kaggle.py.
# Tasks: 'class' (10 characters), 'color' (10), 'half' (binary: class index < 5; a second shape task).
# References in the same protocol: raw input (linear) and per-pixel sigmoids (θ evenly spaced, w = 42.5 mV).
#
# Needs in the notebook inputs: model.py (Zhang code). Internet ON (KMNIST download).
# Accelerator: GPU T4.
# HOW TO RUN
#   1) SMOKE = True  → run interactively (~5 min). Send me the printed output.
#   2) SMOKE = False → Save & Run All. ~13 min per reservoir condition (≈ 30 min in total).
#      Each condition writes its own JSON to /kaggle/working/kmnist_coupling/ and is skipped if done.
#   Send: every file in /kaggle/working/kmnist_coupling/ + the printed output.
# =============================================================================
import os, sys, gc, json, time, importlib, numpy as np, torch
from torchvision import datasets

SMOKE = True

RUN_SET = [('kmnist_c0.020_sigma0', 0.020), ('kmnist_c0.000_sigma0', 0.000)]
CFG = dict(dt=10, t_max=10_000, T_base=325, R0=12.0, cth=0.15, couple=0.02, c0=1.0, Vmin=10.5, Vmax=12.2,
           nb=20, n_train=20_000, n_val=4_000, n_test=10_000, split_seed=42, noise_seed=0, batch=500)
if SMOKE:
    CFG.update(n_train=300, n_val=100, n_test=200, batch=100, nb=4)   # nb = 4 only for a fast smoke readout
OUT = '/kaggle/working/kmnist_coupling' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

# ---------------- model.py (original reversal rule) ----------------
def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
assert model.VO2.reversal.__name__ == 'reversal'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())
print('device for simulation:', DEV, '| CPU threads for readout:', os.cpu_count())

# ---------------- dataset: same palette and same color labels as the MNIST runs ----------------
NAMES = ['Red', 'Green', 'Blue', 'Yellow', 'Magenta', 'Cyan', 'Orange', 'Purple', 'DkGreen', 'Gray']
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
np.random.seed(42); YC_all = np.random.randint(0, 10, 60000); YC_te_all = np.random.randint(0, 10, 10000)
fm_tr = datasets.KMNIST('/kaggle/working/data', train=True, download=True)
fm_te = datasets.KMNIST('/kaggle/working/data', train=False, download=True)
nTR, nTE = CFG['n_train'], CFG['n_test']
G_tr = fm_tr.data[:nTR].numpy().reshape(nTR, -1).astype(np.float32) / 255
G_te = fm_te.data[:nTE].numpy().reshape(nTE, -1).astype(np.float32) / 255
y_tr = {'class': fm_tr.targets[:nTR].numpy(), 'color': YC_all[:nTR]}
y_te = {'class': fm_te.targets[:nTE].numpy(), 'color': YC_te_all[:nTE]}
for d in (y_tr, y_te): d['half'] = (d['class'] < 5).astype(int)
volts = lambda G, yc: CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G * L[yc][:, None]
V_tr, V_te = volts(G_tr, y_tr['color']), volts(G_te, y_te['color'])
print(f'✓ KMNIST | train {nTR}, test {nTE} | ink fraction (p > 0): '
      f'{(G_te > 0).mean():.3f}')

# ---------------- reservoir (identical to coupling_sweep_kaggle.py) ----------------
NS = CFG['t_max'] // CFG['dt']; SPB = NS // CFG['nb']
def reset_vo2(c):
    v = c.VO2; T0 = torch.full((v.N,), CFG['T_base'] - 0.1, device=DEV)
    v.delta = torch.ones(v.N, device=DEV); v.reversed = torch.zeros(v.N, device=DEV)
    v.gr = v.g_major(T0); v.Tr = T0.clone(); v.Tpr = v.Tpr_func(); v.T_last = T0.clone()

S_ENV_DEFAULT = 1 - 4 * CFG['couple']                        # 0.92 Sth for every c

def make_reservoir(cval, B):
    with torch.device(DEV):
        c = model.Circuit2D(B, 28, 28, 0.0, CFG['R0'], 0.0, CFG['cth'], CFG['couple'], 1.0, CFG['T_base'])
    c.C0 = c.C0 * CFG['c0']; c.R0C0 = c.R0 * c.C0
    c.S_couple = cval * c.Sth
    assert abs(c.S_env - S_ENV_DEFAULT * c.Sth) < 1e-12
    return c

def simulate(c, V):
    B = V.shape[0]
    with torch.device(DEV):
        reset_vo2(c)
        c.set_input(V=torch.as_tensor(V, dtype=torch.float32))
        y = torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)
        R_init = c.VO2.R(y[:, 1].reshape(-1)).reshape(B, 784)
        feat = torch.full((B, 784, CFG['nb']), -float('inf'))
        metal_prev = torch.zeros(B, 784, dtype=torch.bool)
        n_sw = torch.zeros(B, 784, dtype=torch.int32); t_first = torch.full((B, 784), -1.0)
        for i in range(NS):
            Rt = c.VO2.R(y[:, 1].reshape(-1)).reshape(B, 784)
            metal = Rt < 0.2 * R_init; onset = metal & ~metal_prev
            n_sw += onset.int(); t_first[onset & (t_first < 0)] = i * CFG['dt']; metal_prev = metal
            dy = c.step(0, y)
            b = i // SPB
            feat[:, :, b] = torch.maximum(feat[:, :, b], c.IR)
            y = y + dy * CFG['dt']
        assert torch.isfinite(feat).all(), 'non-finite features'
    return feat.reshape(B, -1).cpu().numpy(), n_sw.cpu().numpy(), t_first.cpu().numpy()

def extract(cval, V, tag):
    n, B = len(V), CFG['batch']; X = np.zeros((n, 784 * CFG['nb']), np.float32)
    NSW = np.zeros((n, 784), np.int16); TF = np.zeros((n, 784), np.float32)
    c = make_reservoir(cval, B); t0 = time.time()
    for k, i0 in enumerate(range(0, n, B)):
        i1 = min(i0 + B, n); Vb = V[i0:i1]
        if i1 - i0 < B: Vb = np.vstack([Vb, np.full((B - (i1 - i0), 784), CFG['Vmin'], np.float32)])
        f, s, t = simulate(c, Vb)
        X[i0:i1], NSW[i0:i1], TF[i0:i1] = f[:i1 - i0], s[:i1 - i0], t[:i1 - i0]
        if k == 0:
            print(f'    {tag}: first batch {time.time() - t0:.1f} s → ~{(time.time() - t0) * n / B / 60:.0f} min', flush=True)
    del c; torch.cuda.empty_cache() if DEV == 'cuda' else None
    return X, NSW, TF

# ---------------- P5 readout (as in coupling_sweep_kaggle.py, tasks renamed) ----------------
TASKS = {'class': 10, 'color': 10, 'half': 2}
COLS, k_ = {}, 0
for t, m in TASKS.items(): COLS[t] = slice(k_, k_ + m); k_ += m
ALPHAS = 10.0 ** np.arange(-6, 6.01, 0.5)

def onehot(y):
    Y = -np.ones((len(y['class']), k_)); r = np.arange(len(Y))
    for t in TASKS: Y[r, COLS[t].start + y[t]] = 1
    return Y

def readout(Xtr, Xte):
    with torch.device('cpu'):
        is_val = np.zeros(len(Xtr), bool)
        is_val[np.random.RandomState(CFG['split_seed']).permutation(len(Xtr))[:CFG['n_val']]] = True
        fit = ~is_val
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
        edge = [t for t in TASKS if best[t] in (ALPHAS[0], ALPHAS[-1])]
        n = len(Xtr); m = (Zf.sum(0) + Zv.sum(0)) / n; ym = Y.mean(0)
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
    ix = {nm: i for i, nm in enumerate(NAMES)}; off = cm.sum() - np.trace(cm)
    inp = sum(cm[ix[a], ix[b]] + cm[ix[b], ix[a]] for a, b in [('Red', 'DkGreen'), ('Green', 'Orange')])
    return dict(test_acc=acc, alpha=best, alpha_at_grid_edge=edge, val_acc=va, n_masked=int(const.sum()),
                confusion_color=cm.tolist(), colour_err_in_pairs=float(inp / max(off, 1)),
                per_class_color={NAMES[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(10)})

def show(name, r):
    a = r['test_acc']
    print(f'    {name:28s}: class {100*a["class"]:6.2f} | color {100*a["color"]:6.2f} | half {100*a["half"]:6.2f}'
          + (f'  ⚠ α at grid edge: {r["alpha_at_grid_edge"]}' if r['alpha_at_grid_edge'] else ''), flush=True)

# ---------------- 1) static references (CPU, cheap) ----------------
for name, make in (('kmnist_raw_input', lambda V: V),
                   ('kmnist_perpixel_sigmoid',                       # θ evenly spaced, w = 42.5 mV, 20 per pixel
                    lambda V: (1 / (1 + np.exp(-(V[:, :, None] - np.linspace(CFG['Vmin'], CFG['Vmax'], 20)[None, None, :])
                                               / 0.0425))).reshape(len(V), -1).astype(np.float32))):
    path = f'{OUT}/{name}.json'
    if os.path.exists(path): show(name, json.load(open(path))); continue
    t0 = time.time(); r = readout(make(V_tr), make(V_te))
    r.update(name=name, protocol=dict(**CFG, smoke=SMOKE), minutes=(time.time() - t0) / 60)
    json.dump(r, open(path, 'w'), indent=1); show(name, r)

# ---------------- 2) reservoir runs ----------------
for name, cval in RUN_SET:
    path = f'{OUT}/{name}.json'
    if os.path.exists(path): show(name, json.load(open(path))); continue
    t0 = time.time(); print(f'\n===== {name}: c = {cval}, S_env = {S_ENV_DEFAULT} Sth, σ = 0 =====', flush=True)
    Xtr, _, _ = extract(cval, V_tr, 'train')
    Xte, NSW, TF = extract(cval, V_te, 'test')
    t_sim = (time.time() - t0) / 60
    ink = V_te > CFG['Vmin'] + 1e-6; ok = TF >= 0
    sw = dict(switches_mean=float(NSW.mean()), frac_never=float((~ok).mean()),
              t_first_median_ink_ns=float(np.median(TF[ok & ink])) if (ok & ink).any() else None,
              t_first_median_bg_ns=float(np.median(TF[ok & ~ink])) if (ok & ~ink).any() else None)
    print(f'    switching (test): {sw}', flush=True)
    t1 = time.time(); r = readout(Xtr, Xte); t_ro = (time.time() - t1) / 60
    r.update(name=name, cond=dict(couple=cval, c0=CFG['c0'], cth=CFG['cth'], noise=0.0,
                                  S_env_over_Sth=S_ENV_DEFAULT, S_couple_over_Sth=cval),
             protocol=dict(**CFG, alpha_grid=ALPHAS.tolist(), smoke=SMOKE, dataset='KMNIST',
                           readout='P5: standardised, sd<1e-6 masked, ridge, α per task on val, refit on all train',
                           features='max VO2 current per 500-ns bin, 784×20'),
             switching_test=sw, minutes=dict(sim=t_sim, readout=t_ro))
    json.dump(r, open(path, 'w'), indent=1); show(name, r)
    print(f'    simulation {t_sim:.1f} min, readout {t_ro:.1f} min', flush=True)
    del Xtr, Xte, NSW, TF; gc.collect()

# ---------------- summary ----------------
print('\n========== SUMMARY (test accuracy, %, Colored KMNIST, σ = 0) ==========')
R = {n: json.load(open(f'{OUT}/{n}.json')) for n in
     ['kmnist_raw_input', 'kmnist_perpixel_sigmoid'] + [n for n, _ in RUN_SET] if os.path.exists(f'{OUT}/{n}.json')}
for n, r in R.items(): show(n, r)
if all(n in R for n, _ in RUN_SET):
    a1, a0 = R['kmnist_c0.020_sigma0']['test_acc'], R['kmnist_c0.000_sigma0']['test_acc']
    print('\nEffect of coupling (c = 0.02 minus c = 0), percentage points:')
    for t in TASKS: print(f'    {t:9s}: {100*(a1[t]-a0[t]):+6.2f}')
    print('Colored MNIST, same protocol: digit +4.22, parity +3.35, color −15.05')
