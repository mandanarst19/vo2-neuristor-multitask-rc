# =============================================================================
# State geometry vs thermal coupling — STANDALONE Kaggle cell (new analysis for the CSF version)
# =============================================================================
# QUESTION: WHY does the coupling trade amplitude (colour) for spatial (digit, parity) information?
#   We measure, for each coupling c (σ = 0, same protocol and features as the coupling sweep):
#   (1) EFFECTIVE DIMENSION of the reservoir states across images:
#       participation ratio PR = (Σλ)² / Σλ² of the feature covariance, and n90 = number of principal
#       components for 90 % of the variance. Computed from the n×n Gram matrix (same non-zero
#       eigenvalues as the 15,680×15,680 covariance). Standardised features (as the readout sees them).
#       Reported on 3 disjoint blocks of N_BLOCK test images → mean ± sd.
#   (2) SPATIAL CORRELATION vs DISTANCE: Pearson correlation across images between the response
#       (max current over the whole 10 µs) of neuristor i and of the neuristor r pixels to its right / below,
#       r = 1, 2, 3, 4, 6, 8. Pairs with a constant response are skipped. Computed twice: over all images, and
#       WITHIN each colour (the per-colour mean is removed first, then averaged over colours). The within-colour
#       version removes the correlation that all pixels share because the colour scales the whole image,
#       so it isolates the spatial spread through the substrate.
#   (3) LOCAL AMPLITUDE FIDELITY: R² between the response of neuristor i and its OWN input voltage V_i
#       across images, mean over neuristors with a varying input. High = amplitude coding (colour).
#   (4) TEMPORAL SYNCHRONY inside one image: Pearson correlation between the 20-bin current traces of
#       nearest neighbours, mean over images and over neighbour pairs whose traces vary.
#   Expected direction (NOT assumed in the code): more coupling → higher spatial correlation, lower local
#   fidelity. Whether the effective dimension rises or falls is the open question.
#
# NEEDS in the notebook inputs: model.py (Zhang code) and paper1_data.json. Internet ON (MNIST).
# Accelerator: GPU T4 (CPU also works, ~5× slower).
# HOW TO RUN: SMOKE = True first (~3 min) → send me the printed output.
#             SMOKE = False → Save & Run All (~3–4 min per condition, ~30 min in total).
# OUTPUT: /kaggle/working/state_geometry/<name>.json and summary.json → send me all files + the output.
# =============================================================================
import os, sys, gc, json, time, importlib, numpy as np, torch
from torchvision import datasets

SMOKE = True
ADD_C0 = True                     # also C0 × 0.5 and × 1.5 at c = 0.02 (links to the memory results)

# (name, c, C0 factor)
RUN_SET = [('c0.000', 0.000, 1.0), ('c0.005', 0.005, 1.0), ('c0.010', 0.010, 1.0),
           ('c0.020', 0.020, 1.0), ('c0.030', 0.030, 1.0), ('c0.040', 0.040, 1.0)]
if ADD_C0:
    RUN_SET += [('c0.020_C0.5', 0.020, 0.5), ('c0.020_C1.5', 0.020, 1.5)]
CFG = dict(dt=10, t_max=10_000, T_base=325, R0=12.0, cth=0.15, couple=0.02, Vmin=10.5, Vmax=12.2,
           nb=20, n_block=1000, n_blocks=3, batch=500, noise_seed=0)
DISTS = [1, 2, 3, 4, 6, 8]
if SMOKE:
    RUN_SET = [RUN_SET[0], RUN_SET[3]]
    CFG.update(n_block=60, n_blocks=2, batch=60)
OUT = '/kaggle/working/state_geometry' + ('_smoke' if SMOKE else ''); os.makedirs(OUT, exist_ok=True)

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
NAMES = J['sigma0_60k_final']['color_order']
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
              [1, .5, 0], [.5, 0, 1], [0, .5, 0], [.5, .5, .5]], np.float32)
L = P @ np.array([0.299, 0.587, 0.114], np.float32)
np.random.seed(42); _ = np.random.randint(0, 10, 60000); YC_te_all = np.random.randint(0, 10, 10000)
assert (np.bincount(YC_te_all, minlength=10) == np.array(J['sigma0_60k_final']['confusion_color']).sum(1)).all()
mn_te = datasets.MNIST('/kaggle/working/data', train=False, download=True)
N = CFG['n_block'] * CFG['n_blocks']
G = mn_te.data[:N].numpy().reshape(N, -1).astype(np.float32) / 255
V_all = CFG['Vmin'] + (CFG['Vmax'] - CFG['Vmin']) * G * L[YC_te_all[:N]][:, None]
print(f'✓ dataset verified | {N} test images ({CFG["n_blocks"]} blocks of {CFG["n_block"]})')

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

def simulate(c, V):
    B = V.shape[0]
    with torch.device(DEV):
        reset_vo2(c); c.set_input(V=torch.as_tensor(V, dtype=torch.float32))
        y = torch.stack([torch.zeros(B, 784), torch.full((B, 784), float(CFG['T_base']))], dim=1)
        feat = torch.full((B, 784, CFG['nb']), -float('inf'))
        for i in range(NS):
            dy = c.step(0, y)
            b = i // SPB; feat[:, :, b] = torch.maximum(feat[:, :, b], c.IR)
            y = y + dy * CFG['dt']
        assert torch.isfinite(feat).all()
    return feat.cpu().numpy()                                       # (B, 784, nb)

def extract(cval, c0, V):
    n, B = len(V), CFG['batch']; X = np.zeros((n, 784, CFG['nb']), np.float32)
    c = make_reservoir(cval, c0, B); t0 = time.time()
    for k, i0 in enumerate(range(0, n, B)):
        i1 = min(i0 + B, n); Vb = V[i0:i1]
        if i1 - i0 < B: Vb = np.vstack([Vb, np.full((B - (i1 - i0), 784), CFG['Vmin'], np.float32)])
        X[i0:i1] = simulate(c, Vb)[:i1 - i0]
        if k == 0: print(f'    first batch {time.time() - t0:.1f} s → ~{(time.time() - t0) * n / B / 60:.1f} min', flush=True)
    del c
    if DEV == 'cuda': torch.cuda.empty_cache()
    return X

# ---------------- measures ----------------
def eff_dim(F):
    """F: (n, d). Standardise per feature (sd < 1e-6 → dropped), Gram eigenvalues → PR and n90."""
    F = F.astype(np.float64); sd = F.std(0); keep = sd > 1e-6
    Z = (F[:, keep] - F[:, keep].mean(0)) / sd[keep]
    lam = np.clip(np.linalg.eigvalsh(Z @ Z.T), 0, None)[::-1]
    pr = lam.sum() ** 2 / (lam ** 2).sum()
    n90 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.90) + 1)
    return float(pr), n90, int(keep.sum())

def corr_vs_dist(M, col=None):
    """M: (n, 784) response per image. Mean Pearson correlation across images for horizontal and vertical
    pairs at distance r. col given → the mean of each colour is removed first (within-colour correlation)."""
    A = M.reshape(len(M), 28, 28).astype(np.float64)
    if col is None: A = A - A.mean(0)
    else:
        for k in np.unique(col): A[col == k] -= A[col == k].mean(0)
    sd = np.sqrt((A ** 2).mean(0)); ok = sd > 1e-9
    out = {}
    for r in DISTS:
        vals = []
        for a, b, oa, ob in ((A[:, :, :-r], A[:, :, r:], ok[:, :-r], ok[:, r:]),
                             (A[:, :-r, :], A[:, r:, :], ok[:-r, :], ok[r:, :])):
            m = oa & ob
            num = (a * b).mean(0)[m]; den = (np.sqrt((a ** 2).mean(0)) * np.sqrt((b ** 2).mean(0)))[m]
            vals.append(num / den)
        v = np.concatenate(vals); out[r] = (float(v.mean()), int(v.size))
    return out

def local_fidelity(M, V):
    M = M.astype(np.float64); V = V.astype(np.float64)
    Mc, Vc = M - M.mean(0), V - V.mean(0)
    sm, sv = np.sqrt((Mc ** 2).mean(0)), np.sqrt((Vc ** 2).mean(0)); ok = sv > 1e-9
    r = np.zeros(784); good = ok & (sm > 1e-12)
    r[good] = (Mc * Vc).mean(0)[good] / (sm * sv)[good]
    return float((r[ok] ** 2).mean()), int(ok.sum())

def synchrony(X):
    """X: (n, 784, nb). Correlation of the time traces of nearest neighbours inside each image."""
    T = X.reshape(len(X), 28, 28, -1).astype(np.float64)
    T = T - T.mean(-1, keepdims=True); s = np.sqrt((T ** 2).mean(-1)); ok = s > 1e-9
    vals = []
    for a, b, sa, sb, oa, ob in ((T[:, :, :-1], T[:, :, 1:], s[:, :, :-1], s[:, :, 1:], ok[:, :, :-1], ok[:, :, 1:]),
                                 (T[:, :-1], T[:, 1:], s[:, :-1], s[:, 1:], ok[:, :-1], ok[:, 1:])):
        m = oa & ob
        vals.append(((a * b).mean(-1)[m]) / (sa * sb)[m])
    v = np.concatenate(vals)
    return float(v.mean()), int(v.size)

# ---------------- runs ----------------
summary = {}
for name, cval, c0 in RUN_SET:
    path = f'{OUT}/{name}.json'
    if os.path.exists(path):
        print(f'{name}: done — skip'); summary[name] = json.load(open(path)); continue
    print(f'\n===== {name}: c = {cval}, C0 × {c0}, σ = 0 =====', flush=True); t0 = time.time()
    X = extract(cval, c0, V_all)
    blocks = []
    for k in range(CFG['n_blocks']):
        sl = slice(k * CFG['n_block'], (k + 1) * CFG['n_block'])
        Xb, Vb = X[sl], V_all[sl]; Mb = Xb.max(-1)
        pr, n90, nkeep = eff_dim(Xb.reshape(len(Xb), -1))
        pr_m, n90_m, _ = eff_dim(Mb)                                # one number per neuristor (no time)
        cd = corr_vs_dist(Mb); cw = corr_vs_dist(Mb, YC_te_all[:N][sl]); fid, nfid = local_fidelity(Mb, Vb); syn, nsyn = synchrony(Xb)
        blocks.append(dict(PR=pr, n90=n90, n_features_kept=nkeep, PR_max_only=pr_m, n90_max_only=n90_m,
                           corr_vs_dist={str(r): cd[r][0] for r in DISTS}, n_pairs={str(r): cd[r][1] for r in DISTS},
                           corr_within_colour={str(r): cw[r][0] for r in DISTS}, local_R2=fid, n_local=nfid,
                           synchrony=syn, n_sync_pairs=nsyn))
    agg = lambda key: (float(np.mean([b[key] for b in blocks])), float(np.std([b[key] for b in blocks])))
    res = dict(name=name, couple=cval, c0=c0, sigma=0.0, smoke=SMOKE, cfg=CFG, blocks=blocks,
               mean_sd={k: agg(k) for k in ('PR', 'n90', 'PR_max_only', 'local_R2', 'synchrony')},
               corr_vs_dist_mean={str(r): float(np.mean([b['corr_vs_dist'][str(r)] for b in blocks])) for r in DISTS},
               corr_within_colour_mean={str(r): float(np.mean([b['corr_within_colour'][str(r)] for b in blocks])) for r in DISTS},
               minutes=(time.time() - t0) / 60)
    ms = res['mean_sd']
    print(f'    PR {ms["PR"][0]:.1f} ± {ms["PR"][1]:.1f} | n90 {ms["n90"][0]:.0f} | PR(max only) {ms["PR_max_only"][0]:.1f}'
          f' | local R² {ms["local_R2"][0]:.3f} | synchrony {ms["synchrony"][0]:.3f}')
    print('    corr vs distance (all)          :', {r: round(v, 3) for r, v in res['corr_vs_dist_mean'].items()})
    print('    corr vs distance (within colour):', {r: round(v, 3) for r, v in res['corr_within_colour_mean'].items()})
    print(f'    {res["minutes"]:.1f} min', flush=True)
    json.dump(res, open(path, 'w'), indent=1); summary[name] = res
    del X; gc.collect()

json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
print('\n========== SUMMARY (mean over blocks) ==========')
print(f'{"name":14s} {"PR":>7s} {"n90":>5s} {"PRmax":>7s} {"locR2":>6s} {"sync":>6s}  within-colour corr: {"r=1":>6s} {"r=4":>6s} {"r=8":>6s}')
for n, r in summary.items():
    m = r['mean_sd']; c = r['corr_within_colour_mean']
    print(f'{n:14s} {m["PR"][0]:7.1f} {m["n90"][0]:5.0f} {m["PR_max_only"][0]:7.1f} {m["local_R2"][0]:6.3f} '
          f'{m["synchrony"][0]:6.3f}                      {c["1"]:6.3f} {c["4"]:6.3f} {c["8"]:6.3f}')
print(f'\nSend me every file in {OUT}/ and this output.')
