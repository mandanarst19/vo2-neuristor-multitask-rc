"""Graphical abstract (Elsevier: >= 1328 x 531 px, 300 dpi, one panel, minimal text).
Top: input -> VO2 array (isolated vs heat-coupled) -> three readouts vs coupling.
Bottom: four key results, every number from paper1_data.json / the manuscript.
Inputs : paper1_data.json, snapshots_img78.npz (image 78, digit 9, Yellow; sigma = 0)
Output : graphical_abstract.{pdf,png,tif}
Usage  : python make_graphical_abstract.py paper1_data.json snapshots_img78.npz OUTDIR
"""
import sys, json, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

JS, SNP, OUT = sys.argv[1:4]
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans'],
                     'font.size': 13, 'axes.linewidth': 1.0, 'pdf.fonttype': 42})
TC = {'digit': '#0072B2', 'color': '#D55E00', 'parity': '#009E73'}

J = json.load(open(JS))
acc = {0.0: J['coupling_control_20k']['runs']['uncoupled_sigma0']['test_acc']}
for k, v in J['coupling_sweep_20k']['runs'].items():
    acc[float(k[1:6])] = v['test_acc']
cs = sorted(acc)
S = np.load(SNP)
assert list(S['t_ns']) == [1900, 2100, 2500, 2850]
K = 3                                                       # 2.85 µs: isolated background switches at once
V = S['V'].astype(float); g = (V - 10.5) / (12.2 - 10.5); g = g / g.max()
rgb = np.stack([g, g, 0 * g], -1).reshape(28, 28, 3)        # image 78 is Yellow -> RGB (1, 1, 0)

# numbers quoted in the bottom row (checked against the JSON where they are stored)
F = J['sigma0_60k_final']['windows']
assert abs(F['bins 0-3']['test_acc']['color'] - 0.5254) < 1e-4
raw_color = J['baselines_60k']['A_raw_input_linear']['color']; assert abs(raw_color - 0.2232) < 1e-4

W, H = 13.28, 5.31
fig = plt.figure(figsize=(W, H), dpi=300)
def ax_at(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
def title(x, t, sub):
    fig.text(x / W, 5.0 / H, t, ha='center', va='center', fontsize=15, weight='bold')
    fig.text(x / W, 4.68 / H, sub, ha='center', va='center', fontsize=11.5, color='0.35')
Y0, S0 = 1.95, 2.25                                         # image row: bottom, size

# ---- 1) input ----
a = ax_at(0.45, Y0, S0, S0); a.imshow(rgb, interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
for s in a.spines.values(): s.set_color('0.6')
title(1.575, 'One input', 'colored digit → voltages')

# ---- 2) array: time of the first switch (as in Fig. 1(f)) ----
for i, (key, lab) in enumerate([('uncoupled_tfirst', 'isolated (c = 0)'), ('coupled_tfirst', 'heat-coupled (c = 0.02)')]):
    x0 = 3.62 + i * 2.38
    a = ax_at(x0, Y0, S0, S0)
    im = a.imshow(S[key].reshape(28, 28) / 1000, cmap='viridis', vmin=2.0, vmax=2.85, interpolation='nearest')
    a.set_xticks([]); a.set_yticks([])
    fig.text((x0 + S0 / 2) / W, (Y0 + S0 + 0.17) / H, lab, ha='center', fontsize=12.5)
cb = fig.colorbar(im, cax=ax_at(8.3, Y0, 0.08, S0), ticks=[2.0, 2.4, 2.8]); cb.ax.tick_params(labelsize=10)
title(6.075, 'Heat-coupled VO₂ relaxation oscillators', 'time of the first switch (µs)')
fig.patches.append(FancyBboxPatch((3.5 / W, 1.6 / H), 5.15 / W, 3.62 / H, transform=fig.transFigure,
                                  boxstyle='round,pad=0.01,rounding_size=0.02', fc='none', ec='0.7', lw=1.0))

# ---- 3) three readouts vs coupling ----
a = ax_at(9.95, Y0 + 0.05, 2.45, 2.3)
for t in ('color', 'digit', 'parity'):
    y = [100 * acc[c][t] for c in cs]
    a.plot(cs, y, '-o', color=TC[t], lw=2.4, ms=5)
    a.text(0.0425, y[-1], t, color=TC[t], fontsize=12.5, va='center', weight='bold')
a.set_xlim(-0.002, 0.041); a.set_ylim(74, 98)
a.set_xticks([0, 0.02, 0.04]); a.set_yticks([75, 85, 95])
a.set_xlabel('thermal coupling c', fontsize=12, labelpad=2); a.set_ylabel('accuracy (%)', fontsize=12)
a.tick_params(labelsize=11)
for s in ('top', 'right'): a.spines[s].set_visible(False)
title(11.6, 'Three linear readouts', 'coupling trades color for shape')

# ---- arrows ----
for x0, x1 in ((2.82, 3.42), (8.73, 9.3)):
    fig.patches.append(FancyArrowPatch((x0 / W, (Y0 + S0 / 2) / H), (x1 / W, (Y0 + S0 / 2) / H),
                                       transform=fig.transFigure, arrowstyle='-|>', mutation_scale=28,
                                       lw=2.4, color='0.35'))

# ---- bottom row: four key results ----
CARDS = [
    ('Collective dynamics', 'switching spreads as a front,\n25× beyond heat conduction;\nstate dimension 6× lower', '#5E3C99'),
    ('Excitable front', 'in a chain, the front crosses devices\nbelow their own threshold;\ntime per device $\\propto c^{-1/2}$', '#E7298A'),
    ('Beyond linear smoothing', 'at c = 0.02 the array beats\na blurred input on digit\nand color at once', '#B8860B'),
]
cw, gap, x = 4.1, 0.3, 0.27
for head, body, col in CARDS:
    fig.patches.append(FancyBboxPatch((x / W, 0.1 / H), cw / W, 1.3 / H, transform=fig.transFigure,
                                      boxstyle='round,pad=0.003,rounding_size=0.03', fc='white', ec=col, lw=1.8))
    fig.text((x + cw / 2) / W, 1.17 / H, head, ha='center', va='center', fontsize=13.5, weight='bold', color=col)
    fig.text((x + cw / 2) / W, 0.58 / H, body, ha='center', va='center', fontsize=11.5, color='0.12',
             linespacing=1.3)
    x += cw + gap

for ext in ('pdf', 'png', 'tif'):
    fig.savefig(f'{OUT}/graphical_abstract.{ext}', dpi=300,
                **({'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tif' else {}))
print('saved', OUT)
