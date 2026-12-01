"""Rebuild every analysis figure and table from hazel_results/.  From the repo root:  python analysis/run_all.py"""
import time

import fig_calibration, fig_headline, fig_mechanism, fig_noise, fig_raw_abs_error

for name, module in [("headline (1-3)", fig_headline), ("calibration (4-5)", fig_calibration),
                     ("noise (6-7)", fig_noise), ("mechanism (8-11)", fig_mechanism), ("raw E|e| (12)", fig_raw_abs_error)]:
    t0 = time.time()
    print(f"== {name}")
    if hasattr(module, "main"):
        module.main()
    else:
        for fn in module.__all__ if hasattr(module, "__all__") else []:
            fn()
    print(f"   {time.time() - t0:.0f} s")
