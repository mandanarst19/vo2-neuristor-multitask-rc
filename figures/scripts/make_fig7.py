"""Fig. 7 — fading memory of the array without reset, and its use in three temporal tasks.

Input : paper1_data.json  (memory_capacity, temporal_tasks)
Output: fig7_memory.pdf / .svg / .png
Usage : python make_fig7.py paper1_data.json OUTDIR
"""
import sys, json, numpy as np, matplotlib.pyplot as plt
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import iop_style as IOP
IOP.apply(); MM = IOP.MM
JS, OUT = sys.argv[1], sys.argv[2]
J = json.load(open(JS)); MC = J['memory_capacity']['runs']; TT = J['temporal_tasks']
MK = J['memory_checks']['mc']; ESP = J['memory_checks']['esp']
for r in MC.values(): assert not r['smoke']

fig = plt.figure(figsize=(150 * MM, 150 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1, 1], wspace=0.35, hspace=0.85, right=0.93, bottom=0.17, top=0.96)
axA, axE = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
gs2 = gs[1, :].subgridspec(1, 2, width_ratios=[1.3, 0.8], wspace=0.45)
axB, axC = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])

# ---------------- (a) linear memory curves C(d), T_step = 1 µs ----------------
# colours (Okabe–Ito); line styles and markers keep the curves apart in greyscale
COL = dict(default='#0072B2', reset='#E69F00', uncoupled='#B2182B', c05=IOP.C0_COL[0.5], t2='#56B4E9',
           lin='#CC79A7', quad='#009E73')
CURVES = [('T1.0_c0.02_C1.0', 'Default ($c$ = 0.02, $C_0$ × 1)', COL['default'], 'o', '-'),
          ('T1.0_c0.02_C1.0_reset', 'Reset before every input', COL['reset'], 'x', ':'),
          ('T1.0_c0.00_C1.0', 'Uncoupled ($c$ = 0)', COL['uncoupled'], 's', '--'),
          ('T1.0_c0.02_C0.5', '$C_0$ × 0.5', COL['c05'], '^', '-.'),
          ('T2.0_c0.02_C1.0', 'Default, $T_\\mathrm{step}$ = 2 µs', COL['t2'], 'D', '-')]
D = np.arange(0, 11)
for key, lab, col, mk, ls in CURVES:
    per = np.array([p['deg1'][:11] for p in MK[key]['per_seed']]); m, sd = per.mean(0), per.std(0, ddof=1)
    mc = MK[key]['MC_thr0p05']
    axA.fill_between(D, m - sd, m + sd, color=col, alpha=0.15, lw=0)
    axA.plot(D, m, ls, marker=mk, color=col, ms=3.2, lw=0.9, mew=0.7,
             mfc='white' if mk not in ('x',) else col,
             label=f'{lab}; MC = {mc["mean"]:.2f} ± {mc["sd"]:.2f}')
axA.axhline(0.05, color='0.6', lw=0.5, ls=(0, (2, 2)))
axA.set_xlabel('Delay $d$ (input steps)'); axA.set_ylabel('Memory function $C(d)$')
axA.set_xlim(-0.3, 10.3); axA.set_ylim(-0.03, 1.05); axA.set_xticks(range(0, 11, 2))
axA.legend(loc='upper left', bbox_to_anchor=(-0.18, -0.22), frameon=False, fontsize=6.3, handlelength=2.6, borderaxespad=0)
for s in ('top', 'right'): axA.spines[s].set_visible(False)

# ---------------- (b) echo-state test: distance between copies with different histories ----------------
def mavg(v, w=20): v = np.asarray(v); return np.convolve(v, np.ones(w) / w, mode='valid')
for key, lab, col in [('T1.0_c0.02_C1.0', 'Default', COL['default']), ('T1.0_c0.00_C1.0', 'Uncoupled ($c$ = 0)', COL['uncoupled']),
                      ('T1.0_c0.02_C0.5', '$C_0$ × 0.5', COL['c05'])]:
    e = ESP[key]; xs = np.arange(20, len(e['feat_rel_dist_AB']) + 1)
    axE.plot(xs, mavg(e['feat_rel_dist_AB']), '-', color=col, lw=1.0, label=lab)
    axE.plot(xs, mavg(e['feat_rel_dist_AC']), '--', color=col, lw=0.8)
axE.set_xlabel('Common input step'); axE.set_ylabel('Relative feature distance')
axE.set_xlim(0, 400); axE.set_ylim(0, 1.3)
axE.legend(loc='upper left', bbox_to_anchor=(0.0, -0.22), frameon=False, fontsize=6.3, handlelength=2.0, borderaxespad=0, ncol=1)
for s_ in ('top', 'right'): axE.spines[s_].set_visible(False)

# ---------------- (c) NMSE, Mackey–Glass and NARMA-2 ----------------
CAT = [('Array, reset', COL['reset'], '////'), ('Array, no reset', COL['default'], ''),
       ('Delay line (2), linear', COL['lin'], '\\\\\\\\'), ('Delay line (2), quadratic', COL['quad'], '....')]
TS = J['memory_checks']['tasks']        # three input sequences and masks: mean and sd
def vals(task, k='mean'):
    R = TS[task]['runs']; B = TS[task]['baselines']
    return [R['T2.0_c0.02_C1.0_reset'][k], R['T2.0_c0.02_C1.0'][k], B['delay_line_2_linear'][k], B['delay_line_2_quadratic'][k]]
EK = dict(ecolor='#333333', elinewidth=0.7, capsize=1.5)
w = 0.19; x0 = np.arange(2)
for i, (lab, fc, h) in enumerate(CAT):
    v = [vals('mackeyglass')[i], vals('narma2')[i]]; e = [vals('mackeyglass', 'sd')[i], vals('narma2', 'sd')[i]]
    axB.bar(x0 + (i - 1.5) * w, v, w, color=fc, edgecolor='#333333', lw=0.5, hatch=h, label=lab, yerr=e, error_kw=EK)
pers = TS['mackeyglass']['baselines']['persistence']['mean']
axB.plot([-0.45, 0.45], [pers, pers], color='0.4', lw=0.7, ls=(0, (3, 2)))
axB.text(-0.45, pers + 0.006, 'persistence', fontsize=6.3, va='bottom', ha='left', color='0.3')
axB.set_xticks(x0); axB.set_xticklabels(['Mackey–Glass', 'NARMA-2'])
axB.set_ylabel('Test NMSE'); axB.set_ylim(0, 0.34)
axB.legend(loc='upper left', bbox_to_anchor=(0.0, -0.14), ncol=2, frameon=False, fontsize=6.5, handlelength=1.4,
           borderaxespad=0, columnspacing=1.2)
for s in ('top', 'right'): axB.spines[s].set_visible(False)

# ---------------- (d) error rate, sine/square ----------------
v = vals('sinesquare'); e = vals('sinesquare', 'sd')
for i, (lab, fc, h) in enumerate(CAT):
    axC.bar(i, v[i], 0.7, color=fc, edgecolor='#333333', lw=0.5, hatch=h, yerr=e[i], error_kw=EK)
axC.axhline(12.5, color='0.4', lw=0.7, ls=(0, (3, 2)))
axC.text(1.02, 12.5, 'expected\nfrom current\nsample', fontsize=6.3, va='center', ha='left', color='0.3',
         transform=axC.get_yaxis_transform(), clip_on=False, linespacing=1.0)
axC.set_xticks([])
axC.set_ylabel('Test error (%)'); axC.set_xlabel('Sine/square')
axC.set_ylim(0, 55)
for s in ('top', 'right'): axC.spines[s].set_visible(False)

IOP.save(fig, f'{OUT}/fig7_memory', 150, labels=[(axA, 'a', -10), (axE, 'b', -10), (axB, 'c', -10), (axC, 'd', -10)])
print('MC:', {k: round(MC[k]['MC_lin_thr0.05'], 2) for k, *_ in CURVES})
print('MG:', [round(a, 3) for a in vals('mackeyglass')], 'NARMA2:', [round(a, 3) for a in vals('narma2')],
      'sine/square:', [round(a, 1) for a in v])
