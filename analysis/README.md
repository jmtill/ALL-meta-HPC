# Analysis of the Hazel results

Run from the repo root (needs the `allmeta` env, plus matplotlib):
```bash
python analysis/run_all.py            # every figure and table, ~1 min
python analysis/fig_headline.py       # or one group at a time
```
Inputs: `hazel_results/main/` (summary + per-query predictions) and `hazel_results/tune/`; `allmeta/data/` for the
measured replicate statistics. Outputs: `analysis/figures/<name>.png` (300 dpi) and `.svg`, `analysis/tables/*.csv`.
Every figure passes `check_figure.py` (automated layout check) before it is saved.

| # | Figure | Script | Question it answers |
|---|---|---|---|
| 01a | `fewshot_curves_all_models` | fig_headline | NLPD and RMSE vs k, every model (median over liquids; ▲ = off-scale) |
| 01b | `fewshot_curves_by_family` | fig_headline | same, one family per column, interquartile bands, baseline in black |
| 02 | `verdict_forest` | fig_headline | rule A per liquid: ΔNLPD vs single-task, wins of 15, sign-test p |
| 03 | `winloss_heatmap` | fig_headline | which liquids each model helps or hurts |
| 04 | `calibration_coverage_z2` | fig_calibration | 95% coverage and z² vs k |
| 05 | `pit_histograms` | fig_calibration | shape of the miscalibration (over-confident, biased) at k = 3 and 40 |
| 06 | `noise_models_cv_by_liquid` | fig_noise | Phase 16: noise levels in 5-fold CV, per liquid |
| 07 | `predicted_vs_measured_noise` | fig_noise | each model's predicted trial noise vs the measured replicate noise |
| 08a/b | `trial_trajectories`, `context_vs_query_shift` | fig_mechanism | the Sobol start vs the optimized query trials |
| 09 | `gain_vs_descriptor_distance` | fig_mechanism | does transfer help less for unusual liquids? |
| 10 | `tuning_grids` | fig_mechanism | nested tuning scores; choices at a grid edge |
| 11 | `cost_vs_accuracy` | fig_mechanism | CPU time vs gain |
| 12a-c | `raw_abs_error_*` | fig_raw_abs_error | mean abs(error) on the raw scale: folded normal vs exp(log), regret |

Conventions: rule A = NLPD averaged over k = 3, 5, 10, paired per liquid against single-task homoskedastic;
PACOH seeds are averaged before pairing. Colour = model family, line style/marker = variant (`common.STYLE`).
