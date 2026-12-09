# Thermal coupling trades amplitude for spatial information in a multi-task VO₂ neuristor array

Simulation scripts, result data and figure scripts for the paper *Thermal coupling trades amplitude for spatial information in a multi-task VO₂ neuristor array* (submitted to *Chaos, Solitons & Fractals*).

A simulated 28 × 28 array of thermally coupled VO₂ neuristors is used as a reservoir. For the image tasks, the input is static and the array is reset before each image, so in this protocol the array acts as a fixed nonlinear feature map, close to a physical extreme learning machine. Without a reset between inputs, the same array has a short fading memory of about one input, which is measured with the memory capacity and three temporal benchmarks (paper Appendix C). Each Colored MNIST image is encoded as one input voltage per pixel. From the same 15,680 features (784 neurons × 20 time bins of 0.5 µs), three readouts are trained at the same time: digit (10 classes), colour (10 classes) and parity (2 classes). The array itself is never trained.

Archived version: see the Zenodo record linked from this repository (v1.1 holds all scripts of the CSF version; v1.0: [https://doi.org/10.5281/zenodo.24692481](https://doi.org/10.5281/zenodo.24692481)).

---

## Main results (test set, 10,000 images)

| Result | Digit | Colour | Parity | Data key in `results/paper1_data.json` |
|---|---|---|---|---|
| Coupled array, σ = 0, ridge, 60k | 91.38 % | 81.48 % | 93.43 % | `sigma0_60k_final` |
| Coupled array, σ = 0, logistic readout (colour) | – | 90.45 % | – | `logistic_sigma0_60k` |
| Coupled array, σ = 2×10⁻⁴, 3 noise seeds, ridge | 87.37 ± 0.28 % | 78.19 ± 0.47 % | 90.00 ± 0.26 % | `baselines_60k.reservoir_sigma2e-4_*` |
| Uncoupled array (c = 0), σ = 0, ridge, 60k | 86.87 % | 96.24 % | 89.34 % | `uncoupled_60k_ridge_logistic` |
| Uncoupled array, logistic readout (colour) | – | 96.11 % | – | `uncoupled_60k_ridge_logistic` |
| Random tanh features (g = 4, s = 4, selected on validation), ridge, 5 seeds | 95.22 ± 0.09 % | 48.46 ± 0.29 % | 96.47 ± 0.07 % | `tuned_baselines_60k` |
| Per-pixel sigmoids (selected on validation), ridge | 87.15 % | 95.74 % | 89.71 % | `tuned_baselines_60k` |
| Per-pixel sigmoids (selected on validation), logistic readout (colour) | – | 97.90 % | – | `tuned_baselines_60k` |
| Raw input, ridge | 85.00 % | 22.32 % | 88.99 % | `baselines_60k` |
| Colour from the largest input voltage, fixed rule (no training) | – | 100 % | – | `amplitude_baseline_60k` |

**Coupling and switching front** (reduced protocol, 20k, σ = 0 unless stated):

| Result | Digit | Colour | Parity | Data key |
|---|---|---|---|---|
| Coupled array, c = 0.02 | 90.19 % | 78.99 % | 92.56 % | `coupling_sweep_20k` |
| Uncoupled array, c = 0 | 85.97 % | 94.04 % | 89.21 % | `coupling_control_20k` |
| Gaussian blur (σ_b = 0.5 px) + per-pixel sigmoids | 88.67 % | 73.95 % | 92.08 % | `blur_sigmoid_20k` |
| Binary spike features (local maxima above 1 mA), c = 0 / c = 0.02 | 85.86 / 84.93 % | 78.93 / 78.04 % | 89.07 / 88.67 % | `spike_vs_analog_20k` |
| Colored Kuzushiji-MNIST, c = 0 → 0.02 (class / colour / half) | 60.36 → 66.29 % | 84.58 → 75.36 % | 70.50 → 74.12 % | `kmnist_coupling_20k` |
| Switching front at c = 0.02: background 1–4 px from the ink switches 300, 190, 110, 30 ns earlier; reach 4 px (quartiles 2, 4) | | | | `switching_front_fig2sim` |
| Chain of 60 neuristors: front crosses devices below the isolated threshold V* = 9.52 V; time per device ∝ c^−0.48 | | | | `front_regime` |

**Fading memory without reset** (paper Appendix C; c = 0.02, C₀ × 1, σ = 0; mean ± standard deviation over three input sequences and masks):

| Result | Value | Data key |
|---|---|---|
| Memory capacity, T_step = 1 µs (with reset before every input) | 0.83 ± 0.25 (0.00) | `memory_checks` |
| Mackey–Glass one-step prediction, NMSE: no reset / reset | 0.118 ± 0.059 / 0.177 | `memory_checks` |
| NARMA-2, NMSE: no reset / reset | 0.242 ± 0.028 / 0.311 ± 0.003 | `memory_checks` |
| Sine/square classification, error: no reset / reset | 24.2 ± 6.3 % / 12.2 ± 1.2 % | `memory_checks` |

Single-sequence runs (first input sequence) are in `memory_capacity` and `temporal_tasks`.

All numbers in the paper are read from `results/paper1_data.json`. Each entry in that file records its source.

## Repository layout

```
experiments/
  reconstructed/   R1–R6: reconstructions of lost notebooks (see below)
  kaggle/          scripts run in their current form
  analysis/        analyses of stored simulation outputs (no new simulation)
figures/
  scripts/         make_fig*.py + iop_style.py (shared figure style)
  pdf/             final figures as submitted
results/
  paper1_data.json all numbers used in the paper, with provenance
  front_regime/    chain and 2D-array runs of front_regime_kaggle.py (input of Fig. 6)
  blur_sigmoid/    all runs of blur_sigmoid_kaggle.py (Fig. 5b)
src/
  README.md        where to get model.py (VO₂ neuristor model of Zhang et al.)
```

## Which script produces which result

| Script | Produces | Data key | Protocol |
|---|---|---|---|
| `experiments/reconstructed/R1_final_sigma0_60k.py` | main result, all time windows, sliding windows, confusion matrices | `sigma0_60k_final` | 60k, σ = 0 |
| `experiments/reconstructed/R2_noise_seeds_sigma2e-4.py` | three noise seeds at σ = 2×10⁻⁴ | `baselines_60k.reservoir_sigma2e-4_*` | 60k |
| `experiments/reconstructed/R3_baselines_ABD.py` | raw-input, random-tanh and per-pixel sigmoid baselines with fixed hyperparameters (ridge) | `baselines_60k` | 60k |
| `experiments/kaggle/tuned_baselines_kaggle.py` | random-tanh and per-pixel sigmoid baselines with hyperparameters selected on validation (random tanh over 5 seeds), ridge and logistic | `tuned_baselines_60k` | 60k |
| `experiments/kaggle/amplitude_baseline_kaggle.py` | amplitude-only controls: largest-voltage rule, voltage histogram, 20 largest voltages | `amplitude_baseline_60k` | 60k |
| `experiments/reconstructed/R4_fig2_sim.py` | switching simulation `fig2_sim.npz` (Figs 1 and 3) | `switching_sigma0` | 1,000 test images |
| `experiments/reconstructed/R5_diagnostics_dt.py` | switching vs noise for dt = 10 and 5 ns (Fig. 7d) | `diagnostics_dt` | 1,024 test images |
| `experiments/reconstructed/R6_jitter.py` | switch-time jitter across noise realisations | `jitter_sigma2e-4` | 32 test images × 8 realisations |
| `experiments/kaggle/logistic_sigma0_kaggle.py` | logistic colour readout, coupled array and raw input | `logistic_sigma0_60k` | 60k |
| `experiments/kaggle/logistic_Cext_sigma0_kaggle.py` | logistic colour readout with C extended below 10⁻² (grid-edge check) | `logistic_sigma0_60k_Cext` | 60k |
| `experiments/kaggle/logistic_uncoupled_kaggle.py` | uncoupled array, ridge and logistic readout | `uncoupled_60k_ridge_logistic` | 60k |
| `experiments/kaggle/logistic_D_kaggle.py` | per-pixel sigmoid baseline: ridge 60k and 20k, logistic colour | `baseline_D_logistic_and_20k` | 60k / 20k |
| `experiments/kaggle/logistic_D_Cext_kaggle.py` | same baseline, logistic with C ∈ {0.1, 1, 10} | `baseline_D_logistic_and_20k.logistic_60k_C_extension` | 60k |
| `experiments/kaggle/c0_sigma_grid_kaggle.py` | C₀ × σ grid (Fig. 7a–c) | `c0_sigma_grid_20k` | 20k |
| `experiments/kaggle/coupling0_kaggle.py` | uncoupled control at σ = 0 and 2×10⁻⁴, S_env control, image-78 snapshots | `coupling_control_20k` | 20k |
| `experiments/kaggle/coupling_sweep_kaggle.py` | coupling sweep c = 0.005–0.04 (Fig. 5a); selection of c on validation | `coupling_sweep_20k` | 20k |
| `experiments/kaggle/color_independence_kaggle.py` | digit–colour and parity–colour independence of the labels | `colour_label_independence` | labels only |
| `experiments/kaggle/rt_loop_kaggle.py` | R–T hysteresis of the device model (Fig. A1), `rt_loop.json` | `vo2_R_325K` (check value) | one element |
| `experiments/kaggle/T_subthreshold_mechanism_60k.py` | frozen-temperature control, sub-threshold window (0–2 µs) | `subthreshold_mechanism_60k` | 60k, σ = 0 |
| `experiments/kaggle/T_sub_precision_60k.py` | frozen-temperature control in float32 and float64 | `sub_precision_60k` | 60k, σ = 0 |
| `experiments/kaggle/T_c0_noise_60k.py` | C₀ × σ check in the 60k protocol | `c0_noise_60k` | 60k |
| `experiments/kaggle/memory_capacity_kaggle.py` | linear and quadratic memory function without reset; reset control; c, C₀ and T_step varied (Fig. C.1a) | `memory_capacity` | time series, CPU |
| `experiments/kaggle/temporal_tasks_kaggle.py` | Mackey–Glass prediction, NARMA-2 and sine/square classification; reset control; delay-line baselines (Fig. C.1c, d) | `temporal_tasks` | time series, CPU |
| `experiments/kaggle/memory_checks_kaggle.py` | memory function and temporal tasks over three input sequences and masks; initial-state (echo-state) test (Fig. C.1) | `memory_checks` | time series, CPU |
| `experiments/kaggle/noise_reversal_test_kaggle.py` | reversals and insulating fraction of neuristors that stop switching under noise | `noise_reversal_test` | 256 test images |
| `experiments/kaggle/c0_sigma_deadband_kaggle.py` | C₀ × σ grid with a dead band in the reversal rule (Fig. 7) | `c0_sigma_deadband_20k` | 20k |
| `experiments/kaggle/state_geometry_coupling_kaggle.py` | effective dimension (participation ratio) and neighbour correlations vs c (Fig. 5c) | `state_geometry_3k` | 3 × 1,000 test images |
| `experiments/kaggle/variation_kaggle.py` | device-to-device variation of T_c, R_a and R_m, with and without coupling | `variation_20k` | 20k |
| `experiments/kaggle/color_seeds_kaggle.py` | two further random colour assignments, c = 0 and 0.02 | `color_seeds_20k` | 20k |
| `experiments/kaggle/kmnist_coupling_kaggle.py` | coupling control on Colored Kuzushiji-MNIST | `kmnist_coupling_20k` | 20k |
| `experiments/kaggle/blur_sigmoid_kaggle.py` | Gaussian blur of the input followed by per-pixel sigmoids, σ_b = 0–4 px (Fig. 5b) | `blur_sigmoid_20k` | 20k |
| `experiments/kaggle/spike_vs_analog_kaggle.py` | binary spike features of Zhang et al. vs analog current features, same simulations | `spike_vs_analog_20k` | 20k |
| `experiments/kaggle/front_regime_kaggle.py` | isolated threshold, chain of 60 neuristors (regime diagram, time per device) and 2D array at lowered V_min (Fig. 6) | `front_regime` | chain; 50 test images |
| `experiments/analysis/switching_front_analysis.py` | delay of background switching vs distance to the ink, reach, front speed, linear steady-state heat profile | `switching_front_fig2sim` | from `fig2_sim.npz` |
| `experiments/kaggle/perturbation_kaggle.py` | 1-mK temperature shift at t = 0 and t = 3 µs (stability of the response) | `perturbation_200` | 200 test images |
| `experiments/kaggle/energy_kaggle.py` | electrical energy per image (Appendix D) | `energy_1k` | 1,000 test images |

The three `T_*` scripts were run again in full on 2026-11-24; all reported accuracies were identical to the first runs. The memory-matched delay-line baselines in `temporal_tasks.*.baselines_memory_matched` (lengths 1, 2, 3, 5 and 10) need no simulation; they were computed with the readout code of `temporal_tasks_kaggle.py`.

**Protocols.** *60k*: 60,000 training images (50,000 fit / 10,000 validation), 10,000 test images. *20k*: the first 20,000 training images (16,000 fit / 4,000 validation), the same 10,000 test images. In both, features are standardised with fit-split statistics, near-constant features are masked, the ridge parameter α is chosen per task on validation from 10⁻⁶ to 10⁶ (steps of 0.5 decade), and the readout is refit on all training images.

**Model settings (all runs).** Explicit Euler, dt = 10 ns, t_max = 10 µs; C₀ = 145.35 pF; R₀ = 12 kΩ; thermal coupling c = 0.02; substrate heat loss S_env = 0.92 S_th, held fixed when c is changed; T_base = 325 K; input range 10.5–12.2 V, V = 10.5 + 1.7·L·pixel with L = 0.299R + 0.587G + 0.114B. Colour labels: `np.random.seed(42)`, then `randint(0, 10, 60000)` (train) and `randint(0, 10, 10000)` (test).

## About the reconstructed scripts (R1–R6)

The original notebooks for these six experiments were lost. R1–R6 were rewritten from the surviving parts of the original scripts. They share one simulation and readout core, taken from `c0_sigma_grid_kaggle.py`. Each script compares its output with `results/paper1_data.json` and prints `PASS` or `DIFFERENT`.

All six were run in full and checked (`paper1_data.json → reconstruction_checks`):

- **Deterministic results** (R1, R3, R4) reproduce the paper values to within 0.02 percentage points, or one test image.
- **Noisy results** (R2, R5, R6) reproduce the paper values within the seed-to-seed spread. Individual noise realisations are not bit-identical to the originals.

The paper keeps the original values.

## How to run

The scripts were written as single Kaggle notebook cells.

1. Create a Kaggle notebook with a **T4 GPU** and **Internet ON** (MNIST is downloaded by torchvision).
2. Add `model.py` (see `src/README.md`) and `results/paper1_data.json` as notebook inputs. The scripts find both files anywhere under `/kaggle/input`.
3. Paste one script into a cell. Run it first with `SMOKE = True` (a few minutes, small subset). Then set `SMOKE = False` and use *Save & Run All*.
4. Outputs are written to `/kaggle/working/<experiment>/`.

`logistic_D_kaggle.py`, `logistic_D_Cext_kaggle.py` and `color_independence_kaggle.py` need no `model.py` and no GPU. `memory_capacity_kaggle.py` and `temporal_tasks_kaggle.py` simulate one array at a time and run faster on the CPU (accelerator: None); they need `model.py` but no internet. For `temporal_tasks_kaggle.py`, set `TASKS` to one task per notebook to run the three tasks in parallel.

`switching_front_analysis.py` needs only numpy and scipy and runs in seconds.

Typical full-run times on a T4 are given in each script header (from ~1 min to ~5 h).

## Figures

```
python figures/scripts/make_fig1.py         results/fig2_sim.npz OUTDIR   # also reads results/snapshots_img78.npz
python figures/scripts/make_fig2_baselines.py results/paper1_data.json OUTDIR
python figures/scripts/make_fig3.py         results/paper1_data.json fig2_sim.npz snapshots_img78.npz OUTDIR
python figures/scripts/make_fig4.py         results/paper1_data.json OUTDIR
python figures/scripts/make_fig5.py         results/paper1_data.json OUTDIR
python figures/scripts/make_fig6.py         results/paper1_data.json OUTDIR
python figures/scripts/make_fig7.py         results/paper1_data.json OUTDIR
python figures/scripts/make_fig_front.py    results/front_regime OUTDIR/fig_front
python figures/scripts/make_figA1.py        rt_loop.json OUTDIR
python figures/scripts/make_graphical_abstract.py results/paper1_data.json results/snapshots_img78.npz OUTDIR
```

Script names and figure numbers in the paper (CSF version):

| Script | Paper figure |
|---|---|
| `make_fig1.py` … `make_fig4.py` | Figs. 1–4 |
| `make_fig6.py` | Fig. 5 (coupling) |
| `make_fig_front.py` | Fig. 6 (switching front) |
| `make_fig5.py` | Fig. 7 (noise) |
| `make_fig7.py` | Fig. C.1 (memory) |
| `make_figA1.py` | Fig. A.1 |

`fig2_sim.npz` comes from R4, `snapshots_img78.npz` from `coupling0_kaggle.py`, and `rt_loop.json` from `rt_loop_kaggle.py`.

## Requirements

Python 3 with the packages in `requirements.txt`. The simulations were run on Kaggle (Tesla T4).

## Citation

Please cite the paper above. Citation metadata is in `CITATION.cff`.

The VO₂ neuristor model is that of Zhang et al., *Nat. Commun.* **15**, 6986 (2024). Please cite it as well when you use `model.py`.

## License

The scripts in this repository are released under the MIT License (see `LICENSE`). `model.py` is not part of this repository and keeps the license of its authors.
