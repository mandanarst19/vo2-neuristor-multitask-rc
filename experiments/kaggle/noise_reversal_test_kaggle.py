# =============================================================================
# Why does noise suppress switching?  Test of the minor-loop (T_r reset) hypothesis.
# -----------------------------------------------------------------------------
# Hypothesis A (reviewer): every sign change of dT/dt resets the reversal point T_r of the
#   hysteresis model; white noise does this almost every step and keeps F(T) on flat minor
#   branches, so the device never runs away to the metallic state -> a MODEL artifact.
# Hypothesis B (ours): noise keeps the temperature below the transition.
#
# Modes (same circuit, same images, same noise seeds):
#   orig      : model.VO2.reversal unchanged (as in the paper)
#   dead_X    : a reversal is accepted only after the device temperature has moved
#               X kelvin back from its last extreme (dead band, X = 0.05 and 0.2 K).
#               Noise-free dynamics are (almost) unchanged; noise-driven micro-reversals are ignored.
# Per neuron we record: number of switches (R < 0.2 R_init), reversals, max T, min F.
# Decision:
#   switching comes back in dead_X at the same noise  -> A (model artifact)
#   switching stays suppressed and non-switching neurons never reach ~337 K -> B
# Cost: ~25 min on a T4 with N_IMG = 256 (SMOKE: ~1 min).
# =============================================================================
SMOKE = True
N_IMG = 256
B = 64
ROWS = [  # (dt ns, sigma_eq) ; noise in code = sigma_eq*sqrt(10/dt), as in Fig. 5(d)
    (10, 0.0), (10, 2.0e-4), (10, 2.5e-4), (10, 3.0e-4), (5, 0.0), (5, 2.0e-4)]
MODES = ['orig', 'dead_0.05', 'dead_0.2']
C0 = 1.0
if SMOKE: N_IMG, B, ROWS = 64, 64, [(10, 0.0), (10, 2.5e-4)]
CFG = dict(t_max=10_000, T_base=325, R0=12.0, cth=0.15, couple=0.02, Vmin=10.5, Vmax=12.2)
T_HEAT_MID, T_C = 336.9, 332.8   # K: mid-transition on heating (Fig. A1), model Tc

import os, sys, json, time, types, importlib, numpy as np, torch
from torchvision import datasets
OUT = '/kaggle/working/noise_reversal' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

def find(fname):
    for base in ('/kaggle/working', '/kaggle/input'):
        for r, _, fs in os.walk(base):
            if fname in fs: return os.path.join(r, fname)
    raise FileNotFoundError(fname)
sys.path.insert(0, os.path.dirname(find('model.py'))); import model; importlib.reload(model)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); print('device:', DEV)

# ---- images: first N_IMG MNIST test images, colours RandomState(0) (same as diagnostics_dt) ----
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
G = datasets.MNIST('/kaggle/working/data', train=False, download=True).data.numpy().reshape(10000, -1)[:N_IMG] / 255.
yc = np.random.RandomState(0).randint(0, 10, 1024)[:N_IMG]
V = (CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G * L[yc][:, None]).astype(np.float32)

# ---- reversal rules ----
def rev_orig(self, T):                       # copy of model.VO2.reversal + counter
    T = T.clamp(305, 370); dT = T - self.T_last
    if dT.abs().max() > 0.01:
        delta = torch.sign(dT); m = (delta != self.delta) & (delta != 0)
        if m.any():
            self.gr[m] = self.g(T)[m]; self.delta[m] = delta[m]; self.reversed[m] = 1
            self.Tr[m] = T[m]; self.Tpr[m] = self.Tpr_func()[m]; self.rev_count += m.float()
        self.T_last = T

def make_dead(band):
    def rev_dead(self, T):                   # reversal only after moving `band` K back from the last extreme
        T = T.clamp(305, 370)
        up = self.delta > 0
        self.T_ext = torch.where(up, torch.maximum(self.T_ext, T), torch.minimum(self.T_ext, T))
        m = torch.where(up, T < self.T_ext - band, T > self.T_ext + band)
        if m.any():
            self.gr[m] = self.g(T)[m]; self.delta[m] = -self.delta[m]; self.reversed[m] = 1
            self.Tr[m] = T[m]; self.Tpr[m] = self.Tpr_func()[m]; self.rev_count += m.float()
            self.T_ext[m] = T[m]
        self.T_last = T
    return rev_dead

def reset_vo2(v):
    T0 = torch.full((v.N,), CFG['T_base'] - 0.1, device=DEV)
    v.delta = torch.ones(v.N, device=DEV); v.reversed = torch.zeros(v.N, device=DEV)
    v.gr = v.g_major(T0); v.Tr = T0.clone(); v.Tpr = v.Tpr_func(); v.T_last = T0.clone()
    v.T_ext = T0.clone(); v.rev_count = torch.zeros(v.N, device=DEV)

def run(mode, dt, sigma_eq):
    noise = sigma_eq * np.sqrt(10 / dt); NS = CFG['t_max'] // dt
    with torch.device(DEV):
        c = model.Circuit2D(B, 28, 28, 0.0, CFG['R0'], noise, CFG['cth'], CFG['couple'], 1.0, CFG['T_base'])
    c.C0 = c.C0 * C0; c.R0C0 = c.R0 * c.C0
    c.VO2.reversal = types.MethodType(rev_orig if mode == 'orig' else make_dead(float(mode.split('_')[1])), c.VO2)
    SW, RV, TMX, FMN = [], [], [], []; t0 = time.time()
    for b in range(N_IMG // B):
        with torch.device(DEV):
            reset_vo2(c.VO2); c.set_input(V=torch.as_tensor(V[b*B:(b+1)*B]))
            y = torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)
            R_init = c.VO2.R(y[:, 1].reshape(-1)).reshape(B, 784)
            prev = torch.zeros(B, 784, dtype=torch.bool); nsw = torch.zeros(B, 784)
            tmax = y[:, 1].clone(); fmin = torch.ones(B, 784)
            torch.manual_seed(1000 + b)                      # same seeds as diagnostics_dt
            for i in range(NS):
                T = y[:, 1]
                Rt = c.VO2.R(T.reshape(-1)).reshape(B, 784); met = Rt < 0.2 * R_init
                nsw += (met & ~prev).float(); prev = met
                dy = c.step(0, y)
                fmin = torch.minimum(fmin, c.VO2.g(T.reshape(-1).clamp(305, 370)).reshape(B, 784))
                tmax = torch.maximum(tmax, T)
                y = y + dy * dt
            SW.append(nsw.cpu().numpy()); RV.append(c.VO2.rev_count.reshape(B, 784).cpu().numpy())
            TMX.append(tmax.cpu().numpy()); FMN.append(fmin.cpu().numpy())
    SW, RV, TMX, FMN = map(np.concatenate, (SW, RV, TMX, FMN)); never = SW == 0
    r = dict(mode=mode, dt=dt, sigma_eq=sigma_eq, noise_per_step_K=float(noise * dt / CFG['cth']),
             frac_ge3_switches=float((SW >= 3).mean()), switches_mean=float(SW.mean()),
             frac_never_switch=float(never.mean()),
             reversals_per_us_median=float(np.median(RV) / (CFG['t_max'] / 1000)),
             never_switch_Tmax_median=float(np.median(TMX[never])) if never.any() else None,
             never_switch_frac_Tmax_above_336p9=float((TMX[never] > T_HEAT_MID).mean()) if never.any() else None,
             never_switch_frac_Tmax_above_Tc=float((TMX[never] > T_C).mean()) if never.any() else None,
             never_switch_Fmin_median=float(np.median(FMN[never])) if never.any() else None,
             switching_Tmax_median=float(np.median(TMX[~never])) if (~never).any() else None,
             minutes=(time.time() - t0) / 60)
    f = lambda v, fmt: ('—' if v is None else format(v, fmt))
    print(f"{mode:9s} dt={dt:2d} σ={sigma_eq:.1e} | ≥3sw {100*r['frac_ge3_switches']:5.1f}%  never {100*r['frac_never_switch']:5.1f}%"
          f"  sw_mean {r['switches_mean']:.2f}  rev/µs {r['reversals_per_us_median']:5.1f} | never-switch: "
          f"Tmax med {f(r['never_switch_Tmax_median'], '.1f')} K, >336.9 K {f(r['never_switch_frac_Tmax_above_336p9'] and 100*r['never_switch_frac_Tmax_above_336p9'], '.0f')}%,"
          f" Fmin med {f(r['never_switch_Fmin_median'], '.3f')} | {r['minutes']:.1f} min", flush=True)
    return r

REF = {(10, 0.0): (100, 0.6), (10, 2e-4): (85, 4.2), (10, 2.5e-4): (16, 38.2), (10, 3e-4): (3, 42.0),
       (5, 0.0): (100, 0.6), (5, 2e-4): (1, 80.0)}       # paper1_data.json diagnostics_dt, c0 = 1.0, 1024 images
RES = []
for dt, s in ROWS:
    if (dt, s) in REF: print(f'--- dt={dt} σ={s:.1e}   (paper, 1024 images, orig: ≥3sw {REF[(dt, s)][0]}%, rev/µs {REF[(dt, s)][1]})')
    for mode in MODES:
        RES.append(run(mode, dt, s))
        json.dump(RES, open(f'{OUT}/noise_reversal_test.json', 'w'), indent=2)

print('\n================ SUMMARY: % neurons with ≥3 switches ================')
print(f"{'dt, σ':16s}" + ''.join(f'{m:>11s}' for m in MODES))
for dt, s in ROWS:
    print(f'dt={dt:2d} σ={s:.1e}  ' + ''.join(f"{100*r['frac_ge3_switches']:11.1f}" for m in MODES
                                            for r in RES if r['mode'] == m and r['dt'] == dt and r['sigma_eq'] == s))
print('\nSend me this whole output and noise_reversal_test.json.')
