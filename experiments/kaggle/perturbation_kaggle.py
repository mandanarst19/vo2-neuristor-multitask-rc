# =============================================================================
# Sensitivity to small temperature perturbations (paper section 3.5) — STANDALONE Kaggle cell
# =============================================================================
# QUESTION: does the array damp or amplify a small perturbation, and how do the coupling c and the
#   capacitance C0 change this? Same image, two copies of the array (σ = 0):
#     'T0'   : device temperatures at t = 0 shifted by ε·N(0, 1), ε = 1e-3 K (independent per device)
#     'T3us' : the same kick applied at t = 3 µs, when the devices are already switching
#     'V9mV' : input of every ink pixel raised by 9.35 mV · p (p = pixel intensity), i.e. the input
#              difference between the two closest colors (Red / DkGreen) — the smallest color signal
#   For each case we record, as a function of time, the RMS difference of temperature and current between
#   the two copies (over the 784 neuristors, then the geometric mean over images), and at the end:
#     - relative distance of the 15,680 features (max current per 500-ns bin), ||F_a − F_b|| / ||F_a||
#     - fraction of neuristors whose number of switches differs, and mean |Δ t_first| (ns)
#   Comparing 'T0'/'T3us' with 'V9mV' tells whether a tiny thermal kick moves the features as much as
#   the smallest color difference does (this would limit the color accuracy).
#   Growth/decay rate: slope of ln(RMS ΔT) over the first 1 µs after the kick (per µs).
#   NOTE: the reference and the perturbed copy run as two separate batches of the same size, so the
#   global gate of the reversal rule in model.py is not shared between them.
#
# NEEDS in the notebook inputs: model.py (Zhang code) and paper1_data.json. Internet ON (MNIST).
# Accelerator: GPU T4 recommended (CPU also works, ~4× slower).
# HOW TO RUN: SMOKE = True first (~2 min) → send me the printed output.
#             SMOKE = False → Save & Run All (~1–2 min per condition on GPU, ~15 min in total).
# OUTPUT: /kaggle/working/perturbation/<name>.json and summary.json → send me all files + the output.
# =============================================================================
import os, sys, gc, json, time, importlib, numpy as np, torch
from torchvision import datasets

SMOKE = True
RUN_SET = [('c0.000', 0.000, 1.0), ('c0.005', 0.005, 1.0), ('c0.010', 0.010, 1.0), ('c0.020', 0.020, 1.0),
           ('c0.040', 0.040, 1.0), ('c0.020_C0.5', 0.020, 0.5), ('c0.020_C1.5', 0.020, 1.5)]
EPS_K = 1e-3                 # temperature kick (K); float32 resolution near 325 K is ~3e-5 K
DV_PAIR = 0.00935            # V, smallest color difference at full intensity
CFG = dict(dt=10, t_max=10_000, T_base=325, R0=12.0, cth=0.15, couple=0.02, Vmin=10.5, Vmax=12.2,
           nb=20, n_img=200, batch=200, pert_seed=7)
REC_EVERY = 5                # record distances every 5 steps (50 ns)
if SMOKE:
    RUN_SET = [RUN_SET[0], RUN_SET[3]]; CFG.update(n_img=20, batch=20)
OUT = '/kaggle/working/perturbation' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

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
print(f'✓ dataset verified | {N} test images')

# ---------------- reservoir (identical to coupling_sweep_kaggle.py) ----------------
NS = CFG['t_max'] // CFG['dt']; SPB = NS // CFG['nb']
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

def simulate(c, V, kick=None, kick_step=0):
    """Returns temperature and current every REC_EVERY steps, features, switch counts, first-switch times.
    kick: (B, 784) temperature offset added at step kick_step."""
    B = V.shape[0]
    with torch.device(DEV):
        reset_vo2(c); c.set_input(V=torch.as_tensor(V, dtype=torch.float32))
        y = torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)
        R_init = c.VO2.R(y[:, 1].reshape(-1)).reshape(B, 784)
        feat = torch.full((B, 784, CFG['nb']), -float('inf'))
        n_sw = torch.zeros(B, 784, dtype=torch.int32); t_first = torch.full((B, 784), -1.0)
        metal_prev = torch.zeros(B, 784, dtype=torch.bool); Ts, Is = [], []
        kk = None if kick is None else torch.as_tensor(kick, dtype=torch.float32)
        for i in range(NS):
            if kk is not None and i == kick_step: y[:, 1] += kk
            Rt = c.VO2.R(y[:, 1].reshape(-1)).reshape(B, 784)
            metal = Rt < 0.2 * R_init; onset = metal & ~metal_prev
            n_sw += onset.int(); t_first[onset & (t_first < 0)] = i * CFG['dt']; metal_prev = metal
            dy = c.step(0, y)
            b = i // SPB; feat[:, :, b] = torch.maximum(feat[:, :, b], c.IR)
            if i % REC_EVERY == 0: Ts.append(y[:, 1].double().cpu()); Is.append(c.IR.double().cpu())
            y = y + dy * CFG['dt']
    return (torch.stack(Ts, 1).numpy(), torch.stack(Is, 1).numpy(), feat.reshape(B, -1).cpu().numpy(),
            n_sw.cpu().numpy(), t_first.cpu().numpy())

def run_all(cval, c0, V, kick=None, kick_step=0):
    outs = [[] for _ in range(5)]
    for i0 in range(0, len(V), CFG['batch']):
        c = make_reservoir(cval, c0, min(CFG['batch'], len(V) - i0))
        r = simulate(c, V[i0:i0 + CFG['batch']], None if kick is None else kick[i0:i0 + CFG['batch']], kick_step)
        for k in range(5): outs[k].append(r[k])
        del c
    return [np.concatenate(o) for o in outs]

t_rec = np.arange(0, NS, REC_EVERY) * CFG['dt']                 # ns
rng = np.random.RandomState(CFG['pert_seed'])
KICK = rng.normal(0, 1, (N, 784)).astype(np.float32) * EPS_K
CASES = {'T0': dict(kick=KICK, step=0, V=V_all),
         'T3us': dict(kick=KICK, step=3000 // CFG['dt'], V=V_all),
         'V9mV': dict(kick=None, step=0, V=V_all + DV_PAIR * G)}

def compare(ref, per, t_kick_ns):
    Ta, Ia, Fa, Sa, Ta1 = ref; Tb, Ib, Fb, Sb, Tb1 = per
    dT = np.sqrt(((Ta - Tb) ** 2).mean(-1)); dI = np.sqrt(((Ia - Ib) ** 2).mean(-1))       # (img, t)
    gm = lambda a: np.exp(np.log(np.maximum(a, 1e-12)).mean(0))                        # geometric mean over images
    dT_t, dI_t = gm(dT), gm(dI)
    w = (t_rec >= t_kick_ns + 50) & (t_rec <= t_kick_ns + 1000)
    slope = float(np.polyfit(t_rec[w] / 1000, np.log(dT_t[w]), 1)[0]) if w.sum() > 3 else None
    fd = np.linalg.norm(Fa - Fb, axis=1) / np.linalg.norm(Fa, axis=1)
    both = (Ta1 >= 0) & (Tb1 >= 0)
    return dict(dT_rms_K=dT_t.tolist(), dI_rms_mA=dI_t.tolist(),
                growth_rate_per_us_first_1us=slope,
                dT_at={str(t): float(dT_t[np.searchsorted(t_rec, t)]) for t in (1000, 2000, 2500, 3000, 4000, 5000, 7500, 9950)},
                feature_rel_distance=[float(fd.mean()), float(fd.std())],
                frac_neuristors_switch_count_differs=float((Sa != Sb).mean()),
                mean_abs_dt_first_ns=float(np.abs(Ta1[both] - Tb1[both]).mean()) if both.any() else None,
                frac_first_switch_shift_gt_10ns=float((np.abs(Ta1[both] - Tb1[both]) > 10).mean()) if both.any() else None)

summary = {}
for name, cval, c0 in RUN_SET:
    path = f'{OUT}/{name}.json'
    if os.path.exists(path):
        print(f'{name}: done — skip'); summary[name] = json.load(open(path)); continue
    print(f'\n===== {name}: c = {cval}, C0 × {c0}, σ = 0 =====', flush=True); t0 = time.time()
    ref = run_all(cval, c0, V_all)
    res = dict(name=name, couple=cval, c0=c0, eps_K=EPS_K, dV_pair_V=DV_PAIR, n_img=N, smoke=SMOKE,
               t_rec_ns=t_rec.tolist(), cases={})
    for cn, cs in CASES.items():
        per = run_all(cval, c0, cs['V'], cs['kick'], cs['step'])
        r = compare(ref, per, cs['step'] * CFG['dt']); res['cases'][cn] = r
        gr = r['growth_rate_per_us_first_1us']
        print(f'    {cn:5s}: feature distance {r["feature_rel_distance"][0]:.2e} | switch count differs '
              f'{100*r["frac_neuristors_switch_count_differs"]:.1f}% | |Δt_first| {r["mean_abs_dt_first_ns"]} ns | '
              f'growth {"n/a" if gr is None else f"{gr:+.2f}"} /µs | ΔT_rms at 2, 5, 10 µs: '
              f'{r["dT_at"]["2000"]:.1e}, {r["dT_at"]["5000"]:.1e}, {r["dT_at"]["9950"]:.1e} K', flush=True)
        del per; gc.collect()
    res['minutes'] = (time.time() - t0) / 60; print(f'    {res["minutes"]:.1f} min')
    json.dump(res, open(path, 'w')); summary[name] = res
    del ref; gc.collect()

json.dump(summary, open(f'{OUT}/summary.json', 'w'))
print('\n========== SUMMARY: relative feature distance (T0 / T3us / V9mV) and % neuristors with a different switch count ==========')
for n, r in summary.items():
    c = r['cases']
    print(f'{n:14s} ' + ' | '.join(f'{k}: {c[k]["feature_rel_distance"][0]:.2e} ({100*c[k]["frac_neuristors_switch_count_differs"]:.1f}%)' for k in ('T0', 'T3us', 'V9mV')))
print(f'\nSend me every file in {OUT}/ and this output.')
