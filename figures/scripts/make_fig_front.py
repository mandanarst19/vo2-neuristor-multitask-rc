"""Front figure: (a) regime diagram of a 1D chain (seed at 12.2 V, background V_b) in the (c, V_b) plane;
(b) time per device of the propagating front vs c; (c) 2D array: fraction of background pixels switched by
the front vs distance to the nearest ink pixel.
Input : results/front_regime/*.json (front_regime_kaggle.py, 2026-12-08).  Output: fig_front.{pdf,svg,png}
Usage : python make_fig_front.py RESULTS_DIR OUT_BASE
"""
import sys, json, glob, numpy as np, matplotlib.pyplot as plt
import iop_style as S

RD, OUT = sys.argv[1], sys.argv[2]
S.apply()
TH = json.load(open(f'{RD}/threshold.json'))['20000']; VSTAR = 9.52
CH = {json.load(open(f))['c']: json.load(open(f)) for f in glob.glob(f'{RD}/chain_c*.json')}
CS = sorted(CH)

def cat(r):
    if not r['bulk']:
        return {'none': 'none', 'finite': 'fail', 'propagating': 'prop'}[r['regime']]
    return 'bulkfront' if r['d_star'] > 0 else 'bulk'
STY = {'none': dict(c='0.75', m='.', l='no switching'),
       'fail': dict(c='#E6AB02', m='v', l='propagation failure'),
       'prop': dict(c='#5E3C99', m='s', l='propagating front'),
       'bulkfront': dict(c='#E7298A', m='^', l='front, then self-switching'),
       'bulk': dict(c='0.35', m='x', l='self-switching only')}

fig = plt.figure(figsize=(150 * S.MM, 52 * S.MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.45)
ax = [fig.add_subplot(gs[i]) for i in range(3)]

# (a) regime diagram
seen = set()
for i, c in enumerate(CS):
    for r in CH[c]['rows']:
        k = cat(r); s = STY[k]
        ax[0].scatter(i, r['V_b'], s=9 if k != 'none' else 6, c=s['c'], marker=s['m'], lw=0.6,
                      label=s['l'] if k not in seen else None)
        seen.add(k)
ax[0].axhline(VSTAR + 0.01, color='k', lw=0.6, ls='--')
ax[0].set_xticks(range(len(CS))); ax[0].set_xticklabels([f'{c:g}' for c in CS], rotation=60, fontsize=7)
ax[0].set_xlabel('coupling strength c'); ax[0].set_ylabel(r'background voltage $V_b$ (V)')
ax[0].set_xlim(-0.6, len(CS) - 0.4)
h, l = ax[0].get_legend_handles_labels()
order = [l.index(STY[k]['l']) for k in ('none', 'fail', 'prop', 'bulkfront', 'bulk') if STY[k]['l'] in l]
fig.legend([h[o] for o in order], [l[o] for o in order], loc='upper center', ncol=5, frameon=False,
           bbox_to_anchor=(0.5, 1.06), fontsize=7, handletextpad=0.2, columnspacing=0.9, markerscale=1.4)

# (b) time per device vs c (propagating fronts below V*)
cp, med, lo, hi = [], [], [], []
for c in CS:
    v = [r['ns_per_device'] for r in CH[c]['rows'] if cat(r) == 'prop' and 9.30 <= r['V_b'] <= VSTAR + 1e-9
         and r['ns_per_device']]
    if v: cp.append(c); med.append(np.median(v)); lo.append(min(v)); hi.append(max(v))
cp, med, lo, hi = map(np.array, (cp, med, lo, hi))
ax[1].errorbar(cp, med, yerr=[med - lo, hi - med], fmt='s', color=S.AUX, ms=3, lw=0.6, capsize=1.5)
p = np.polyfit(np.log(cp), np.log(med), 1); xx = np.geomspace(cp.min(), cp.max(), 50)
ax[1].plot(xx, np.exp(np.polyval(p, np.log(xx))), color='k', lw=0.6, ls='--')
ax[1].text(0.95, 0.92, rf'$\propto c^{{{p[0]:.2f}}}$', transform=ax[1].transAxes, ha='right', va='top', fontsize=7)
ax[1].set_xscale('log'); ax[1].set_yscale('log')
ax[1].set_xlabel('coupling strength c'); ax[1].set_ylabel('front delay per device (ns)')
ax[1].set_yticks([50, 100, 200]); ax[1].set_yticklabels(['50', '100', '200']); ax[1].minorticks_off()
ax[1].set_xticks([0.005, 0.01, 0.02, 0.04, 0.08]); ax[1].set_xticklabels(['0.005', '0.01', '0.02', '0.04', '0.08'])

# (c) 2D array: fraction of background pixels switched by the front vs distance
cols = {0.005: '#CBB8E0', 0.01: '#9E86C8', 0.02: '#5E3C99', 0.04: '#2D1B4E'}
for c, col in cols.items():
    a = json.load(open(f'{RD}/array_vmin10.500_c{c:.3f}.json'))
    d = [q['d'] for q in a['profile'] if q]; f = [q['frac_switched'] for q in a['profile'] if q]
    ax[2].plot(d, f, '-o', color=col, ms=2.5, lw=0.9, label=f'{c:g}')
a = json.load(open(f'{RD}/array_vmin9.320_c0.020.json'))
ax[2].plot([q['d'] for q in a['profile'] if q], [q['frac_switched'] for q in a['profile'] if q], '--',
           color='#E7298A', lw=0.9, label='0.02 *')
ax[2].set_xlabel('distance to nearest ink pixel (px)'); ax[2].set_ylabel('fraction switched by the front')
ax[2].set_ylim(-0.03, 1.05); ax[2].set_xticks([1, 4, 7, 10])
ax[2].legend(frameon=False, fontsize=6, loc='upper right', bbox_to_anchor=(1.03, 0.68), handlelength=1.4, title='c', title_fontsize=6)
for a_ in ax:
    for s_ in ('top', 'right'): a_.spines[s_].set_visible(False)
S.save(fig, OUT, 150, labels=[(ax[0], 'a', -11), (ax[1], 'b', -11), (ax[2], 'c', -11)])
print('saved', OUT, '| fit exponent', round(p[0], 3))
