# =============================================================================
# Memory capacity of the VO2 neuristor array — STANDALONE Kaggle cell
#
# QUESTION: does the array keep a fading memory of earlier inputs when it is driven by a time-varying
# input and NOT reset between inputs? And how do the thermal coupling c and the capacitance C0 change
# this memory (the same parameters that divide performance between the tasks in the paper)?
#
# PROTOCOL (standard reservoir-computing memory test, Jaeger 2002; nonlinear part as in Dambre et al. 2012):
#   - scalar input u_k ~ U(0, 1), i.i.d., held for T_step (0.5, 1 or 2 µs) on all 784 neuristors;
#   - fixed random input mask m_i ~ U(0, 1): neuristor i gets V_i = Vmin + (Vmax − Vmin) · m_i · u_k
#     (same voltage range as the images: 10.5–12.2 V);
#   - NO reset between inputs (washout of 200 inputs at the start);
#   - features per input step: max and mean VO2 current of every neuristor over the step (1,568 features);
#   - ridge readouts reconstruct P1(z_{k−d}) (linear memory) and P2(z_{k−d}) (quadratic memory),
#     z = 2u − 1, P = Legendre polynomials, for delays d = 0 … D_MAX;
#   - α chosen per target on a validation block (last 20 % of the training block), refit on the whole
#     training block, capacity C(d) = squared correlation between prediction and target on the test block.
#   MC_lin = Σ_{d≥1} C_lin(d) (Jaeger's definition, d = 0 reported separately); C_quad = Σ_{d≥0} C_quad(d).
#
# CONTROL: the same default condition with the array RESET before every input (the protocol of the paper).
#   Any memory that remains in the control comes from the readout, not from the array.
#
# MODEL SETTINGS: as in the paper (dt = 10 ns, R0 = 12 kΩ, Cth_factor 0.15, T_base 325 K, S_env = 0.92 Sth
#   fixed, only S_couple = c·Sth varied, original reversal rule of model.py). σ = 0 unless RUN_NOISE.
#
# RUN: Kaggle, accelerator NONE (CPU). One array (batch 1) runs faster on CPU than on a GPU.
#   Internet not needed. Input: model.py (Zhang et al.) anywhere under /kaggle/input.
#   SMOKE = True first (~1 min), then SMOKE = False and "Save & Run All" (~20–40 min for all conditions).
#   Finished conditions are skipped when the cell is run again in the same session.
# OUTPUT: /kaggle/working/memory_capacity/<name>.json  (+ summary.json)
# =============================================================================
import os, sys, json, time, importlib, numpy as np, torch

SMOKE = True
RUN_NOISE = False            # True adds the default condition at σ = 2e-4 (one more run)

# (name, T_step in µs, c, C0 factor, reset before every input, σ)
RUN_SET = [
    ('T1.0_c0.02_C1.0',        1.0, 0.02, 1.0, False, 0.0),   # default
    ('T1.0_c0.02_C1.0_reset',  1.0, 0.02, 1.0, True,  0.0),   # control: paper protocol (reset)
    ('T1.0_c0.00_C1.0',        1.0, 0.00, 1.0, False, 0.0),   # uncoupled
    ('T1.0_c0.04_C1.0',        1.0, 0.04, 1.0, False, 0.0),   # strong coupling
    ('T1.0_c0.02_C0.5',        1.0, 0.02, 0.5, False, 0.0),   # half capacitance
    ('T1.0_c0.02_C1.5',        1.0, 0.02, 1.5, False, 0.0),
    ('T0.5_c0.02_C1.0',        0.5, 0.02, 1.0, False, 0.0),   # input duration
    ('T2.0_c0.02_C1.0',        2.0, 0.02, 1.0, False, 0.0),
]
if RUN_NOISE:
    RUN_SET.append(('T1.0_c0.02_C1.0_sigma2e-4', 1.0, 0.02, 1.0, False, 2e-4))

CFG = dict(dt=10, T_base=325, R0=12.0, cth=0.15, couple_default=0.02, Vmin=10.5, Vmax=12.2,
           n_wash=200, n_train=3000, n_test=1000, d_max=40, val_frac=0.2,
           input_seed=0, mask_seed=1, noise_seed=0)
ALPHAS = np.logspace(-4, 6, 21)
if SMOKE:
    RUN_SET = RUN_SET[:2]
    CFG.update(n_wash=30, n_train=300, n_test=100, d_max=10)
OUT = '/kaggle/working/memory_capacity' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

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
print('device:', DEV, '| SMOKE' if SMOKE else '| full run', flush=True)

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

def legendre(z, deg):
    return z if deg == 1 else 0.5 * (3 * z ** 2 - 1)

def capacities(X, u):
    """Linear and quadratic memory curves from features X (n, F) and input u (n,)."""
    W, NT, NE, D = CFG['n_wash'], CFG['n_train'], CFG['n_test'], CFG['d_max']
    z = 2 * u.astype(np.float64) - 1
    tr = np.arange(W, W + NT); te = np.arange(W + NT, W + NT + NE)
    nv = int(round(CFG['val_frac'] * NT)); fit, val = tr[:NT - nv], tr[NT - nv:]
    X = X.astype(np.float64)
    mu = X[fit].mean(0); sd = X[fit].std(0); keep = sd > 1e-9
    Z = (X[:, keep] - mu[keep]) / sd[keep]
    def solve_prep(rows):
        A = Z[rows]; m = A.mean(0); Ac = A - m
        lam, Q = np.linalg.eigh(Ac.T @ Ac); lam = np.clip(lam, 0, None)
        return m, Q, lam, Ac
    def r2(p, t):
        if np.std(p) < 1e-12 or np.std(t) < 1e-12: return 0.0
        return float(np.corrcoef(p, t)[0, 1] ** 2)
    m_f, Q_f, lam_f, Ac_f = solve_prep(fit)
    m_t, Q_t, lam_t, Ac_t = solve_prep(tr)
    out = {}
    for deg in (1, 2):
        curve, alphas, edge = [], [], 0
        for d in range(D + 1):
            t_all = legendre(np.roll(z, d), deg)          # target z_{k−d}; rows k ≥ W > D, roll is safe
            yf = t_all[fit]; ym = yf.mean()
            P = Q_f.T @ (Ac_f.T @ (yf - ym))
            Bv = (Z[val] - m_f) @ Q_f
            vs = [r2(Bv @ (P / (lam_f + a)), t_all[val]) for a in ALPHAS]
            ia = int(np.argmax(vs)); a = ALPHAS[ia]; alphas.append(float(a)); edge += ia in (0, len(ALPHAS) - 1)
            yt = t_all[tr]; Pt = Q_t.T @ (Ac_t.T @ (yt - yt.mean()))
            pred = ((Z[te] - m_t) @ Q_t) @ (Pt / (lam_t + a)) + yt.mean()
            curve.append(r2(pred, t_all[te]))
        out[f'deg{deg}'] = dict(curve=curve, alpha=alphas, n_alpha_at_grid_edge=int(edge))
    lin, quad = out['deg1']['curve'], out['deg2']['curve']
    for thr in (0.0, 0.05):
        out[f'MC_lin_thr{thr}'] = float(sum(v for v in lin[1:] if v >= thr))
        out[f'C_quad_thr{thr}'] = float(sum(v for v in quad if v >= thr))
    out['C_lin_d0'] = lin[0]
    out['n_features_used'] = int(keep.sum())
    return out

# ---------------- input sequence and mask (shared by all conditions) ----------------
N_ALL = CFG['n_wash'] + CFG['n_train'] + CFG['n_test']
U = np.random.RandomState(CFG['input_seed']).uniform(0, 1, N_ALL)
MASK = np.random.RandomState(CFG['mask_seed']).uniform(0, 1, 784)

summary = {}
for name, t_step, cval, c0, reset_each, sigma in RUN_SET:
    path = f'{OUT}/{name}.json'
    if os.path.exists(path):
        print(f'✓ {name} already done — skipped'); summary[name] = json.load(open(path)); continue
    print(f'\n===== {name}: T_step {t_step} µs, c = {cval}, C0 × {c0}, reset = {reset_each}, σ = {sigma:g} =====', flush=True)
    t0 = time.time()
    c = make_array(cval, c0, sigma)
    X, n_sw = run_sequence(c, U, MASK, t_step, reset_each)
    sim_min = (time.time() - t0) / 60
    cap = capacities(X, U)
    res = dict(name=name, smoke=SMOKE, cond=dict(T_step_us=t_step, c=cval, c0=c0, reset_each_input=reset_each,
               sigma=sigma, S_env_over_Sth=S_ENV_DEFAULT), protocol=CFG, alphas=ALPHAS.tolist(),
               switches_per_input_mean=float(n_sw[CFG['n_wash']:].mean()),
               switches_per_neuron_per_us=float(n_sw[CFG['n_wash']:].mean() / 784 / t_step),
               minutes=dict(sim=sim_min, total=(time.time() - t0) / 60), **cap)
    json.dump(res, open(path, 'w'), indent=1)
    summary[name] = res
    print(f'  switches per neuron per µs {res["switches_per_neuron_per_us"]:.3f} | C_lin(d=0) {cap["C_lin_d0"]:.3f} | '
          f'MC_lin {cap["MC_lin_thr0.0"]:.2f} (thr 0.05: {cap["MC_lin_thr0.05"]:.2f}) | '
          f'C_quad {cap["C_quad_thr0.0"]:.2f} (thr 0.05: {cap["C_quad_thr0.05"]:.2f})', flush=True)
    print('  linear memory curve C(d), d = 0…10:', ' '.join(f'{v:.2f}' for v in cap['deg1']['curve'][:11]), flush=True)
    del c, X
    if DEV == 'cuda': torch.cuda.empty_cache()

json.dump({k: {kk: v[kk] for kk in ('cond', 'C_lin_d0', 'MC_lin_thr0.0', 'MC_lin_thr0.05', 'C_quad_thr0.0',
                                     'C_quad_thr0.05', 'switches_per_neuron_per_us')} for k, v in summary.items()},
          open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n========== SUMMARY ==========')
print(f'{"condition":28s} {"C(d=0)":>7s} {"MC_lin":>7s} {"MC>0.05":>8s} {"C_quad":>7s} {"sw/neuron/µs":>13s}')
for k, v in summary.items():
    print(f'{k:28s} {v["C_lin_d0"]:7.3f} {v["MC_lin_thr0.0"]:7.2f} {v["MC_lin_thr0.05"]:8.2f} '
          f'{v["C_quad_thr0.0"]:7.2f} {v["switches_per_neuron_per_us"]:13.3f}')
d, r = summary.get('T1.0_c0.02_C1.0'), summary.get('T1.0_c0.02_C1.0_reset')
if d and r:
    print(f'\nMemory carried by the array (default − reset control): MC_lin {d["MC_lin_thr0.05"] - r["MC_lin_thr0.05"]:+.2f}')
print('✓ saved', OUT)
