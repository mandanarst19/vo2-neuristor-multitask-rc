# =============================================================================
# Temporal tasks on the VO2 neuristor array — STANDALONE Kaggle cell
#
# QUESTION: can the short fading memory measured by memory_capacity_kaggle.py be used for standard
# temporal reservoir-computing benchmarks, and how do the coupling c and the capacitance C0 change this?
#
# TASKS (each with its own standard input sequence; same array, same readout procedure):
#   'sinesquare' — waveform classification (Paquot et al. 2012): a random sequence of sine and square
#                  periods, 8 samples per period, values in [0, 1]; target per sample = 1 for sine, 0 for square.
#                  Metric: classification error rate (%) of a ridge readout thresholded at 0.5.
#   'narma2'     — second-order NARMA (Atiya & Parlos 2000): u ~ U(0, 0.5) i.i.d.,
#                  y(k+1) = 0.4 y(k) + 0.4 y(k) y(k−1) + 0.6 u(k)^3 + 0.1; target at step k is y(k+1).
#                  Metric: NMSE = mean((ŷ − y)^2) / var(y) on the test block.
#   'mackeyglass'— one-step prediction of the Mackey–Glass series (τ = 17, a = 0.2, b = 0.1, n = 10;
#                  Euler, step 0.1, transient of 1,000 time units discarded), sampled every 3 time units and
#                  scaled to [0, 1]; target at step k is x(k+1). Metric: NMSE. Run only for the default
#                  condition and its reset control (MG_CONDITIONS), to keep the run short.
#   The input is mapped to the same voltage range as the images: V_i = Vmin + (Vmax − Vmin) · m_i · x_k,
#   x = u for sinesquare and x = u / 0.5 for narma2 (so x is in [0, 1]); m_i ~ U(0, 1) fixed mask.
#
# BASELINES (no array): ridge on a delay line of the raw input, [x_k, x_{k−1}, …, x_{k−9}], and on the same
#   delay line plus all pairwise products and squares (a quadratic expansion) — the reference levels.
#   For mackeyglass also the persistence forecast x̂(k+1) = x(k).
# CONTROL: default array reset before every input (paper protocol, no memory).
#
# READOUT: features = max and mean current of every neuristor over each input step (1,568), standardised,
#   ridge with α chosen on a validation block (last 20 % of training), refit on the whole training block.
#
# RUN: Kaggle, accelerator NONE (CPU). Input: model.py anywhere under /kaggle/input.
#   SMOKE = True first (~2 min), then SMOKE = False and "Save & Run All".
#   Full run ≈ 15–20 min per task and condition at T_step = 2 µs (~4–5 h for all tasks).
#   To cut the wall time, run notebooks at once, e.g. TASKS = ['sinesquare'] in one, ['narma2'] in another,
#   ['mackeyglass'] in a third (Mackey–Glass alone ≈ 40 min).
# OUTPUT: /kaggle/working/temporal_tasks/<task>_<condition>.json  (+ summary.json)
# =============================================================================
import os, sys, json, time, importlib, numpy as np, torch

SMOKE = True
TASKS = ['sinesquare', 'narma2', 'mackeyglass']
MG_CONDITIONS = ('T2.0_c0.02_C1.0', 'T2.0_c0.02_C1.0_reset')

# (name, T_step in µs, c, C0 factor, reset before every input, σ) — T_step = 2 µs: largest memory in the MC run
RUN_SET = [
    ('T2.0_c0.02_C1.0',        2.0, 0.02, 1.0, False, 0.0),   # default
    ('T2.0_c0.02_C1.0_reset',  2.0, 0.02, 1.0, True,  0.0),   # control: reset before every input
    ('T2.0_c0.00_C1.0',        2.0, 0.00, 1.0, False, 0.0),
    ('T2.0_c0.04_C1.0',        2.0, 0.04, 1.0, False, 0.0),
    ('T2.0_c0.02_C0.5',        2.0, 0.02, 0.5, False, 0.0),
    ('T2.0_c0.02_C1.5',        2.0, 0.02, 1.5, False, 0.0),
]
CFG = dict(dt=10, T_base=325, R0=12.0, cth=0.15, couple_default=0.02, Vmin=10.5, Vmax=12.2,
           n_wash=200, n_train=3000, n_test=1000, val_frac=0.2, delay_line=10,
           input_seed=0, mask_seed=1, noise_seed=0)
ALPHAS = np.logspace(-4, 6, 21)
if SMOKE:
    RUN_SET = RUN_SET[:2]
    CFG.update(n_wash=40, n_train=320, n_test=160)
OUT = '/kaggle/working/temporal_tasks' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

# ---------------- model.py ----------------
def find(fname):
    for base in ('/kaggle/working', '/kaggle/input', os.getcwd()):
        for r, _, fs in os.walk(base):
            if fname in fs:
                return os.path.join(r, fname)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
assert model.VO2.reversal.__name__ == 'reversal'
FORCE_CPU = True             # batch 1: CPU is faster than GPU
DEV = 'cpu' if FORCE_CPU or not torch.cuda.is_available() else 'cuda'
torch.set_grad_enabled(False)
print('device:', DEV, '| SMOKE' if SMOKE else '| full run', '| tasks:', TASKS, flush=True)

S_ENV_DEFAULT = 1 - 4 * CFG['couple_default']          # 0.92 Sth, fixed for every c (as in the paper)

def reset_vo2(c):
    v = c.VO2; T0 = torch.full((v.N,), CFG['T_base'] - 0.1, device=DEV)
    v.delta = torch.ones(v.N, device=DEV); v.reversed = torch.zeros(v.N, device=DEV)
    v.gr = v.g_major(T0); v.Tr = T0.clone(); v.Tpr = v.Tpr_func(); v.T_last = T0.clone()

def make_array(cval, c0, sigma):
    with torch.device(DEV):
        c = model.Circuit2D(1, 28, 28, 0.0, CFG['R0'], sigma, CFG['cth'], CFG['couple_default'], 1.0, CFG['T_base'])
    c.C0 = c.C0 * c0; c.R0C0 = c.R0 * c.C0
    c.S_couple = cval * c.Sth
    assert abs(c.S_env - S_ENV_DEFAULT * c.Sth) < 1e-12
    return c

def initial_state():
    return torch.stack([torch.zeros(1, 784, device=DEV),
                        torch.full((1, 784), float(CFG['T_base']), device=DEV)], dim=1)

def run_sequence(c, u, mask, t_step_us, reset_each):
    """Drive the array with u (one value per input step). Returns features (n, 1568) and switch counts."""
    spi = int(round(t_step_us * 1000 / CFG['dt'])); n = len(u)
    dV = CFG['Vmax'] - CFG['Vmin']
    mask_t = torch.as_tensor(mask, dtype=torch.float32, device=DEV)[None]
    X = np.zeros((n, 2 * 784), np.float32); n_sw = np.zeros(n, np.int32)
    reset_vo2(c); y = initial_state()
    R_init = c.VO2.R(y[:, 1].reshape(-1)).reshape(1, 784)
    metal_prev = torch.zeros(1, 784, dtype=torch.bool, device=DEV)
    torch.manual_seed(CFG['noise_seed'])
    t0 = time.time()
    for k in range(n):
        if reset_each:
            reset_vo2(c); y = initial_state(); metal_prev[:] = False
        c.set_input(V=CFG['Vmin'] + dV * mask_t * float(u[k]))
        imax = torch.full((1, 784), -float('inf'), device=DEV); isum = torch.zeros(1, 784, device=DEV)
        sw = torch.zeros((), dtype=torch.int32, device=DEV)
        for _ in range(spi):
            Rt = c.VO2.R(y[:, 1].reshape(-1)).reshape(1, 784)
            metal = Rt < 0.2 * R_init; sw += (metal & ~metal_prev).sum().int(); metal_prev = metal
            dy = c.step(0, y)
            imax = torch.maximum(imax, c.IR); isum += c.IR
            y = y + dy * CFG['dt']
        X[k, :784] = imax[0].cpu().numpy(); X[k, 784:] = (isum[0] / spi).cpu().numpy(); n_sw[k] = int(sw)
        if k == 49 or (k + 1) % 1000 == 0:
            el = time.time() - t0
            print(f'    input {k + 1}/{n} | {el / 60:.1f} min | ~{el / (k + 1) * (n - k - 1) / 60:.0f} min left', flush=True)
    assert np.isfinite(X).all(), 'non-finite features'
    return X, n_sw


# ---------------- inputs and targets ----------------
N_ALL = CFG['n_wash'] + CFG['n_train'] + CFG['n_test']
MASK = np.random.RandomState(CFG['mask_seed']).uniform(0, 1, 784)

def make_sinesquare(n, seed):
    rs = np.random.RandomState(seed); k = np.arange(8)
    sine = 0.5 + 0.5 * np.sin(2 * np.pi * k / 8); square = np.r_[np.ones(4), np.zeros(4)]
    x, lab = [], []
    while len(x) < n:
        s = rs.rand() < 0.5
        x.extend(sine if s else square); lab.extend([1.0 if s else 0.0] * 8)
    return np.array(x[:n]), np.array(lab[:n])

def make_narma2(n, seed):
    u = np.random.RandomState(seed).uniform(0, 0.5, n); y = np.zeros(n + 1)
    for k in range(1, n):
        y[k + 1] = 0.4 * y[k] + 0.4 * y[k] * y[k - 1] + 0.6 * u[k] ** 3 + 0.1
    return u / 0.5, y[1:n + 1]          # x in [0, 1]; target at step k is y(k+1)

def make_mackeyglass(n, sample=3, tau=17, h=0.1, transient=1000):
    lag = int(round(tau / h)); per = int(round(sample / h))
    total = int(round(transient / h)) + (n + 2) * per
    x = np.full(total + lag, 1.2)
    for i in range(lag, total + lag - 1):
        xd = x[i - lag]; x[i + 1] = x[i] + h * (0.2 * xd / (1 + xd ** 10) - 0.1 * x[i])
    ser = x[lag + int(round(transient / h))::per][:n + 1]
    ser = (ser - ser.min()) / (ser.max() - ser.min())
    return ser[:n], ser[1:n + 1]          # input x(k), target x(k+1)

INPUTS = {'mackeyglass': make_mackeyglass(N_ALL),
          'sinesquare': make_sinesquare(N_ALL, CFG['input_seed']), 'narma2': make_narma2(N_ALL, CFG['input_seed'])}

# ---------------- readout ----------------
def split():
    W, NT, NE = CFG['n_wash'], CFG['n_train'], CFG['n_test']
    tr = np.arange(W, W + NT); te = np.arange(W + NT, W + NT + NE)
    nv = int(round(CFG['val_frac'] * NT)); return tr, tr[:NT - nv], tr[NT - nv:], te

def score(task, pred, t):
    if task == 'sinesquare':
        return float(100 * np.mean((pred > 0.5) != (t > 0.5)))       # error rate in %
    return float(np.mean((pred - t) ** 2) / np.var(t))                # NMSE

def ridge_eval(X, t, task):
    tr, fit, val, te = split()
    X = X.astype(np.float64); mu = X[fit].mean(0); sd = X[fit].std(0); keep = sd > 1e-9
    Z = (X[:, keep] - mu[keep]) / sd[keep]
    def prep(rows):
        A = Z[rows]; m = A.mean(0); Ac = A - m
        lam, Q = np.linalg.eigh(Ac.T @ Ac); return m, Q, np.clip(lam, 0, None), Ac
    m, Q, lam, Ac = prep(fit); yf = t[fit]; P = Q.T @ (Ac.T @ (yf - yf.mean())); Bv = (Z[val] - m) @ Q
    vs = [score(task, Bv @ (P / (lam + a)) + yf.mean(), t[val]) for a in ALPHAS]
    ia = int(np.argmin(vs)); a = ALPHAS[ia]
    m, Q, lam, Ac = prep(tr); yt = t[tr]; P = Q.T @ (Ac.T @ (yt - yt.mean()))
    pred = ((Z[te] - m) @ Q) @ (P / (lam + a)) + yt.mean()
    return dict(test=score(task, pred, t[te]), alpha=float(a), alpha_at_grid_edge=ia in (0, len(ALPHAS) - 1),
                val_curve=vs, n_features_used=int(keep.sum()))

def delay_line(x, D, quad=False):
    cols = [np.roll(x, d) for d in range(D)]
    if quad:
        cols += [cols[i] * cols[j] for i in range(D) for j in range(i, D)]
    return np.stack(cols, 1)

summary = json.load(open(f'{OUT}/summary.json')) if os.path.exists(f'{OUT}/summary.json') else {}
for task in TASKS:
    x, t = INPUTS[task]
    bpath = f'{OUT}/{task}_baselines.json'
    if not os.path.exists(bpath):
        base = {f'delay_line_{CFG["delay_line"]}': ridge_eval(delay_line(x, CFG['delay_line']), t, task),
                f'delay_line_{CFG["delay_line"]}_quadratic': ridge_eval(delay_line(x, CFG['delay_line'], True), t, task)}
        if task == 'mackeyglass':
            te = split()[3]; base['persistence'] = dict(test=score(task, x[te], t[te]))
        json.dump(base, open(bpath, 'w'), indent=1)
    base = json.load(open(bpath))
    print(f'\n##### {task} — baselines: ' + ' | '.join(f'{k}: {v["test"]:.4g}' for k, v in base.items()), flush=True)
    summary.setdefault(task, {})['baselines'] = {k: v['test'] for k, v in base.items()}
    for name, t_step, cval, c0, reset_each, sigma in RUN_SET:
        if task == 'mackeyglass' and name not in MG_CONDITIONS: continue
        path = f'{OUT}/{task}_{name}.json'
        if os.path.exists(path):
            res = json.load(open(path)); print(f'✓ {task} {name} already done — skipped')
        else:
            print(f'\n===== {task} | {name}: T_step {t_step} µs, c = {cval}, C0 × {c0}, reset = {reset_each} =====', flush=True)
            t0 = time.time(); c = make_array(cval, c0, sigma)
            X, n_sw = run_sequence(c, x, MASK, t_step, reset_each)
            ev = ridge_eval(X, t, task)
            res = dict(task=task, name=name, smoke=SMOKE, metric='error rate %' if task == 'sinesquare' else 'NMSE',
                       cond=dict(T_step_us=t_step, c=cval, c0=c0, reset_each_input=reset_each, sigma=sigma,
                                 S_env_over_Sth=S_ENV_DEFAULT), protocol=CFG, alphas=ALPHAS.tolist(),
                       switches_per_neuron_per_us=float(n_sw[CFG['n_wash']:].mean() / 784 / t_step),
                       minutes=(time.time() - t0) / 60, **ev)
            json.dump(res, open(path, 'w'), indent=1); del c, X
        summary[task][name] = res['test']
        print(f'  {task} {name}: {res["metric"]} = {res["test"]:.4g} (α = {res["alpha"]:g}'
              f'{", AT GRID EDGE" if res["alpha_at_grid_edge"] else ""})', flush=True)
        json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)

print('\n========== SUMMARY (sinesquare: error rate %; narma2 and mackeyglass: NMSE; lower is better) ==========')
for task, v in summary.items():
    print(f'--- {task}'); [print(f'  {k:32s} {vv if isinstance(vv, dict) else round(vv, 4)}') for k, vv in v.items()]
print('✓ saved', OUT)
