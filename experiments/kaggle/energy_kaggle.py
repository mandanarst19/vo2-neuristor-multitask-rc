# =============================================================================
# Energy per image — STANDALONE Kaggle cell (new analysis for the CSF version)
# =============================================================================
# QUESTION: how much electrical energy does the array use to process one image, and how do the
#   coupling c and the capacitance C0 change it? σ = 0, same model and inputs as the paper.
# QUANTITIES (summed over the 784 neuristors, mean ± sd over images):
#   E_VO2    = ∫ V·I dt           Joule energy dissipated in the VO2 devices
#   E_R0     = ∫ (V0 − V)²/R0 dt   energy dissipated in the series resistors
#   E_supply = ∫ V0 (V0 − V)/R0 dt energy taken from the voltage sources
#   CHECK: E_supply = E_VO2 + E_R0 + ½ C0 V(t_max)² (energy balance of the RC circuit, Euler scheme → ~1 %)
#   Also: E_VO2 per switching event (switch = R < 0.2 R(t = 0), as in the paper), and the cumulative energy
#   at t = 1, 2, 2.5, 5 and 10 µs (the colour information is present before the first switch, ~2 µs).
# UNITS: V in volts, R in kΩ, t in ns → power in mW, energy in pJ (1 mW · 1 ns = 1 pJ).
#
# NEEDS in the notebook inputs: model.py (Zhang code) and paper1_data.json. Internet ON (MNIST).
# Accelerator: NONE (CPU) is fine.
# HOW TO RUN: SMOKE = True first (~2 min) → send me the printed output.
#             SMOKE = False → Save & Run All (~2–4 min per condition on CPU, ~30 min in total).
# OUTPUT: /kaggle/working/energy/<name>.json and summary.json → send me all files + the output.
# =============================================================================
import os, sys, gc, json, time, importlib, numpy as np, torch
from torchvision import datasets

SMOKE = True
RUN_SET = [('c0.000', 0.000, 1.0), ('c0.005', 0.005, 1.0), ('c0.010', 0.010, 1.0),
           ('c0.020', 0.020, 1.0), ('c0.030', 0.030, 1.0), ('c0.040', 0.040, 1.0),
           ('c0.020_C0.5', 0.020, 0.5), ('c0.020_C1.5', 0.020, 1.5)]
CFG = dict(dt=10, t_max=10_000, T_base=325, R0=12.0, cth=0.15, couple=0.02, Vmin=10.5, Vmax=12.2,
           n_img=1000, batch=500)
T_MARK_NS = [1000, 2000, 2500, 5000, 10000]
if SMOKE:
    RUN_SET = [RUN_SET[0], RUN_SET[3]]; CFG.update(n_img=40, batch=40)
OUT = '/kaggle/working/energy' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

# ---------------- model.py (original reversal rule, as in the paper) ----------------
def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            for f in fs:
                if f == fname or (fname.endswith('.json') and f.startswith(fname[:-5]) and f.endswith('.json')):
                    return os.path.join(r, f)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
assert model.VO2.reversal.__name__ == 'reversal'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())
print('device:', DEV)

# ---------------- dataset (same verified reconstruction as the coupling sweep) ----------------
J = json.load(open(find('paper1_data.json')))
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
np.random.seed(42); _ = np.random.randint(0, 10, 60000); YC_te_all = np.random.randint(0, 10, 10000)
assert (np.bincount(YC_te_all, minlength=10) == np.array(J['sigma0_60k_final']['confusion_color']).sum(1)).all()
mn_te = datasets.MNIST('/kaggle/working/data', train=False, download=True)
N = CFG['n_img']
G = mn_te.data[:N].numpy().reshape(N, -1).astype(np.float32) / 255
V_all = CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G * L[YC_te_all[:N]][:, None]
INK = G > 0
print(f'✓ dataset verified | {N} test images')

# ---------------- reservoir (identical to coupling_sweep_kaggle.py) ----------------
NS = CFG['t_max'] // CFG['dt']; MARK = {t // CFG['dt'] - 1: t for t in T_MARK_NS}
S_ENV_DEFAULT = 1 - 4 * CFG['couple']

def reset_vo2(c):
    v = c.VO2; T0 = torch.full((v.N,), CFG['T_base'] - 0.1, device=DEV)
    v.delta = torch.ones(v.N, device=DEV); v.reversed = torch.zeros(v.N, device=DEV)
    v.gr = v.g_major(T0); v.Tr = T0.clone(); v.Tpr = v.Tpr_func(); v.T_last = T0.clone()

def make_reservoir(cval, c0, B):
    with torch.device(DEV):
        c = model.Circuit2D(B, 28, 28, 0.0, CFG['R0'], 0.0, CFG['cth'], CFG['couple'], 1.0, CFG['T_base'])
    c.C0 = c.C0 * c0; c.R0C0 = c.R0 * c.C0
    c.S_couple = cval * c.Sth
    assert abs(c.S_env - S_ENV_DEFAULT * c.Sth) < 1e-12
    return c

def simulate(c, V):
    """Per image and neuristor: E_VO2, E_R0, E_supply (pJ), cumulative E_VO2 at the marks, switch count."""
    B = V.shape[0]; dt = CFG['dt']
    with torch.device(DEV):
        reset_vo2(c); V0 = torch.as_tensor(V, dtype=torch.float32); c.set_input(V=V0)
        y = torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)
        R_init = c.VO2.R(y[:, 1].reshape(-1)).reshape(B, 784)
        E_vo2 = torch.zeros(B, 784, dtype=torch.float64); E_r0 = torch.zeros_like(E_vo2); E_sup = torch.zeros_like(E_vo2)
        marks = {}; n_sw = torch.zeros(B, 784, dtype=torch.int32); metal_prev = torch.zeros(B, 784, dtype=torch.bool)
        for i in range(NS):
            Rt = c.VO2.R(y[:, 1].reshape(-1)).reshape(B, 784)
            metal = Rt < 0.2 * R_init; n_sw += (metal & ~metal_prev).int(); metal_prev = metal
            dy = c.step(0, y); V1 = y[:, 0]
            E_vo2 += (c.IR * V1).double() * dt                         # mW · ns = pJ
            E_r0 += ((V0 - V1) ** 2 / c.R0).double() * dt
            E_sup += (V0 * (V0 - V1) / c.R0).double() * dt
            if i in MARK: marks[MARK[i]] = E_vo2.sum(1).cpu().numpy().copy()
            y = y + dy * dt
        E_cap = (0.5 * c.C0 * y[:, 0] ** 2).double()                    # pF · V² = pJ
    return (E_vo2.cpu().numpy(), E_r0.cpu().numpy(), E_sup.cpu().numpy(), E_cap.cpu().numpy(),
            marks, n_sw.cpu().numpy())

summary = {}
for name, cval, c0 in RUN_SET:
    path = f'{OUT}/{name}.json'
    if os.path.exists(path):
        print(f'{name}: done — skip'); summary[name] = json.load(open(path)); continue
    print(f'\n===== {name}: c = {cval}, C0 × {c0}, σ = 0 =====', flush=True); t0 = time.time()
    c = make_reservoir(cval, c0, CFG['batch'])
    acc = {k: [] for k in ('vo2', 'r0', 'sup', 'cap', 'nsw', 'vo2_ink', 'vo2_bg')}; mk = {t: [] for t in T_MARK_NS}
    for k, i0 in enumerate(range(0, N, CFG['batch'])):
        i1 = min(i0 + CFG['batch'], N); Vb = V_all[i0:i1]; nb_ = i1 - i0
        if nb_ < CFG['batch']: Vb = np.vstack([Vb, np.full((CFG['batch'] - nb_, 784), CFG['Vmin'], np.float32)])
        ev, er, es, ec, m, ns = simulate(c, Vb)
        ink = INK[i0:i1]
        acc['vo2'].append(ev[:nb_].sum(1)); acc['r0'].append(er[:nb_].sum(1)); acc['sup'].append(es[:nb_].sum(1))
        acc['cap'].append(ec[:nb_].sum(1)); acc['nsw'].append(ns[:nb_].sum(1))
        acc['vo2_ink'].append((ev[:nb_] * ink).sum(1)); acc['vo2_bg'].append((ev[:nb_] * ~ink).sum(1))
        for t in T_MARK_NS: mk[t].append(m[t][:nb_])
        if k == 0: print(f'    first batch {time.time() - t0:.1f} s', flush=True)
    del c
    A = {k: np.concatenate(v) for k, v in acc.items()}; M = {t: np.concatenate(v) for t, v in mk.items()}
    bal = (A['sup'] - A['vo2'] - A['r0'] - A['cap']) / A['sup']
    ms = lambda a: [float(a.mean()), float(a.std())]
    res = dict(name=name, couple=cval, c0=c0, sigma=0.0, smoke=SMOKE, n_img=N, units='pJ per image (784 neuristors)',
               E_VO2=ms(A['vo2']), E_R0=ms(A['r0']), E_supply=ms(A['sup']), E_cap_end=ms(A['cap']),
               E_VO2_ink=ms(A['vo2_ink']), E_VO2_background=ms(A['vo2_bg']),
               switches_per_image=ms(A['nsw'].astype(float)),
               E_VO2_per_switch_pJ=float(A['vo2'].sum() / max(A['nsw'].sum(), 1)),
               E_VO2_per_neuristor_pJ=float(A['vo2'].mean() / 784),
               E_VO2_cumulative={str(t): ms(M[t]) for t in T_MARK_NS},
               energy_balance_rel_error=dict(mean=float(bal.mean()), max_abs=float(np.abs(bal).max())),
               minutes=(time.time() - t0) / 60)
    e = res
    print(f'    E_VO2 {e["E_VO2"][0]/1e3:.2f} ± {e["E_VO2"][1]/1e3:.2f} nJ | E_R0 {e["E_R0"][0]/1e3:.2f} nJ | '
          f'E_supply {e["E_supply"][0]/1e3:.2f} nJ | per neuristor {e["E_VO2_per_neuristor_pJ"]:.1f} pJ | '
          f'per switch {e["E_VO2_per_switch_pJ"]:.1f} pJ')
    print('    cumulative E_VO2 (nJ):', {t: round(v[0] / 1e3, 3) for t, v in e['E_VO2_cumulative'].items()})
    print(f'    energy balance: mean rel. error {bal.mean():.2e}, max {np.abs(bal).max():.2e}',
          'OK' if np.abs(bal).max() < 0.02 else '⚠ check')
    print(f'    {res["minutes"]:.1f} min', flush=True)
    json.dump(res, open(path, 'w'), indent=1); summary[name] = res; gc.collect()

json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n========== SUMMARY (per image, mean over images) ==========')
print(f'{"name":14s} {"E_VO2 nJ":>9s} {"E_sup nJ":>9s} {"pJ/neur":>8s} {"pJ/switch":>9s} {"E(2µs) nJ":>9s} {"switches":>8s}')
for n, r in summary.items():
    print(f'{n:14s} {r["E_VO2"][0]/1e3:9.2f} {r["E_supply"][0]/1e3:9.2f} {r["E_VO2_per_neuristor_pJ"]:8.1f} '
          f'{r["E_VO2_per_switch_pJ"]:9.1f} {r["E_VO2_cumulative"]["2000"][0]/1e3:9.3f} {r["switches_per_image"][0]:8.0f}')
print(f'\nSend me every file in {OUT}/ and this output.')
