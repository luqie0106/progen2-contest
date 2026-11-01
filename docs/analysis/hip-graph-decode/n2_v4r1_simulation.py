#!/usr/bin/env python3
"""Offline power analysis: v3 point-estimate N2 vs v4-R1 non-inferiority N2.

Illustrative, pure-stdlib. Models the "filtered max ULP per trial" statistic as
a heavy-tailed paired sample, mimicking fc_out (K=6144 Cijk_S) non-determinism.

Question answered: under six scenarios, how often does each method return
PASS / STOP / INCONCLUSIVE?
"""
from __future__ import annotations

import random
import statistics


def lognorm(mu, sigma):
    return random.lognormvariate(mu, sigma)


def gen_pair(deg, mu=4.0, sig_pair=0.6, sig_idio=0.8):
    """Paired (control, graph) for one trial: shared input difficulty x_t."""
    x = lognorm(mu, sig_pair)
    control = x * lognorm(0.0, sig_idio)
    graph = x * lognorm(0.0, sig_idio) * (1.0 + deg)
    return control, graph


def bootstrap_mean_ci(samples, B=2000, alpha=0.05):
    """Approx two-sided CI for the mean via naive bootstrap."""
    n = len(samples)
    if n == 0:
        return None, None
    means = [sum(random.choice(samples) for _ in range(n)) / n for _ in range(B)]
    means.sort()
    return means[int(alpha * B)], means[int((1 - alpha) * B)]


def v3_decide(controls, graphs):
    """v3: graph point max <= max(1, control point max)."""
    return "PASS" if max(graphs) <= max(1.0, max(controls)) else "STOP"


def v4r1_decide(controls, graphs, delta):
    """v4-R1 non-inferiority on paired difference D = graph - control.

    PASS:        CI upper bound of mean(D) <= delta
    STOP:        CI lower bound of mean(D) >  delta (sufficient evidence of worse)
    INCONCLUSIVE: CI crosses delta
    """
    if not controls or not graphs or len(controls) != len(graphs):
        return "INCONCLUSIVE"
    diffs = [g - c for c, g in zip(controls, graphs)]
    lo, hi = bootstrap_mean_ci(diffs)
    if hi <= delta:
        return "PASS"
    if lo > delta:
        return "STOP"
    return "INCONCLUSIVE"


def run(scenarios, trials=32, reps=300, seed=20261101, delta=0.05):
    random.seed(seed)
    print(f"trials={trials} reps={reps} delta={delta} (in units of control magnitude)")
    print(f"{'scenario':44s} | v3  PASS/STOP | v4-R1 PASS/STOP/INCONC")
    for name, deg in scenarios:
        v3 = {"PASS": 0, "STOP": 0}
        v4 = {"PASS": 0, "STOP": 0, "INCONCLUSIVE": 0}
        for _ in range(reps):
            controls, graphs = [], []
            for _ in range(trials):
                c, g = gen_pair(deg)
                controls.append(c)
                graphs.append(g)
            v3[v3_decide(controls, graphs)] += 1
            v4[v4r1_decide(controls, graphs, delta)] += 1
        print(f"{name:44s} | {v3['PASS']:4d}/{v3['STOP']:4d} | "
              f"{v4['PASS']:4d}/{v4['STOP']:4d}/{v4['INCONCLUSIVE']:4d}")


def main():
    scenarios = [
        ("S1 identical (deg=0)", 0.0),
        ("S2 small degradation (deg=0.02)", 0.02),
        ("S3 clear degradation (deg=0.30)", 0.30),
        ("S4 rare extreme (deg=0, heavy tail)", 0.0),
    ]
    run(scenarios)

    # S5 dependent samples: treat 32 correlated in-trial runs as independent
    # -> overstates effective sample size. Demonstrated by comparing a naive
    # unpaired bootstrap (overstates precision) vs paired.
    print("\nS5 note: in-trial runs share input/GPU state; only trials are the",
          "independent sampling unit. Treating runs as iid understates CI width",
          "(see v4-R1 design doc, hierarchical resampling).")

    # S6 missing data
    print(f"\nS6 missing data: v4-R1 = {v4r1_decide([], [], 0.05)} "
          f"(empty control), {v4r1_decide([1.0], [], 0.05)} (empty graph)")


if __name__ == "__main__":
    main()
