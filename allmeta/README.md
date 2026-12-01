# allmeta

GP models for pipetting error across liquids: heteroskedastic noise models (Phase 16) and transfer /
meta-learning GPs (Phase 17), the factorial that compares them, and the cluster harness that runs it.

```
allmeta/
  core/         shared building blocks
    base.py         Prediction (mean, latent_var, obs_var, quantiles)
    task_gp.py      single-task GP with the paper priors, NOISE_PRIOR, fit_map
    trial_stats.py  per-trial replicate statistics (mean, variance, count) and their GP views
  noise/        Phase 16: what the noise is at each setting
    levels.py       N1 fixed / N2 smoothed / N3 hetGP behind one NoisyGP interface (fit_noise_model)
    hetgp.py        hetGP (Binois, Gramacy & Ludkovski 2018)
    log_normal.py   log-normal GP on mean |e|
    folded.py       E|e| from the signed-error and log-SD GPs (folded normal)
  transfer/     Phase 17: learning from the other liquids
    scaml.py        ScaML-GP (data, descriptor-fixed and descriptor-prior weights)
    hyperbo.py      HyperBO+ (gamma or empirical prior)
    pacoh.py        PACOH (MAP or SVGD)
    pooled_features.py  one GP over (settings, liquid descriptors)
    warm_start.py   descriptor-based warm start (context selection, not a surrogate)
    liquid_features.py  descriptor weights and bandwidth tuning used by ScaML-GP
  evaluation/   the experiment
    tasks.py        data loading, source / context / query split, leakage check
    experiment.py   run_cell: one cell of the factorial over every context size
    gp_metrics.py   RMSE, NLPD, z², coverage, CRPS, Spearman, regret
    verdict.py      the pre-set verdict rule A
  data/         the inputs (complete, uncapped, first optimization run per liquid) and build_data.py
  hazel_hpc/    Slurm harness: sweeps, worker, CLI, job template, env files (see its README)
  meta_gp_handoff/  design decisions, paper cards, reference code and checks
  legacy/       earlier descriptor / feature-selection analysis; not used by the GP pipeline
```

Imports: `from allmeta.transfer.scaml import ScaMLTransfer`, `from allmeta.evaluation.experiment import run_cell`, etc.
Inside the package, modules import each other relatively (`from ..core.task_gp import fit_task_gp`).
Note `allmeta.noise` is now a folder; the noise-level code that was `noise.py` is `noise/levels.py`.
