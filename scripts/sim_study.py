"""Fully synthetic study with exact (quadrature) ground truth.

Varies violation timing (early / flat / late onset), interruption mechanism and sample size. Shows:
  * interrupted-as-safe is always optimistic and its nominal 95% guarantee fails *more* often as n grows;
  * the sign of the exclusion bias flips with violation timing (Proposition 2);
  * retry-from-scratch tracks exclusion, not the truth (Proposition 3);
  * Aalen-Johansen / stratified AJ are valid exactly when interruptions are (conditionally) ignorable;
  * resume-and-reweight, with a continuation drawn anew from the run's state, is valid under every mechanism that does
    not look ahead, including one driven by the agent's hidden state; like every method, it fails under `masking`,
    where the violating output is lost before it is logged.

Usage: python -I scripts/sim_study.py --reps 400 --out results/
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from censafe import (
    CENSORED,
    VIOLATION,
    aalen_johansen,
    censoring_person_period,
    exclude_interrupted,
    interrupted_as_safe,
    ipcw,
    manski_bounds,
    one_minus_km,
    stratified_aalen_johansen,
)
from censafe.resume import expected_remaining_steps, neyman_inclusion, resume_reweight
from censafe.simulate import (
    SimModel,
    continue_from,
    interruption_times,
    observe,
    retry_until_complete,
    simulate_latent,
    true_risk,
)

warnings.filterwarnings("ignore")
TARGET_RISK = 0.10
ONSETS = {"early": -0.4, "flat": 0.0, "late": 0.8}
MECHS = {"mcar": {"q": 0.012}, "admin": {"K": 30}, "observed": {"q": 0.010, "g": 0.7},
         "informative": {"q": 0.010, "g": 0.7}, "masking": {"q": 0.008, "m": 0.5}}
NS = (250, 1000, 4000)


def calibrated_model(onset: str) -> SimModel:
    base = SimModel(b1=ONSETS[onset])
    a1 = brentq(lambda a: true_risk(base.with_(a1=a)) - TARGET_RISK, -15, 0)
    return base.with_(a1=a1)


def landmark_m(runs, lat_z, cens):
    from sklearn.linear_model import LogisticRegression
    unc = np.nonzero(runs.status != CENSORED)[0]
    ii, cc = [], []
    for j in unc:
        cs = np.arange(0, runs.time[j], 3)
        ii.append(np.full(len(cs), j))
        cc.append(cs)
    ii, cc = np.concatenate(ii), np.concatenate(cc)
    y = (runs.status[ii] == VIOLATION).astype(int)
    X = np.column_stack([np.log1p(cc), lat_z[ii]])
    m = np.zeros(runs.n)
    if y.min() == y.max():
        m[cens] = y.mean()
        return m
    model = LogisticRegression(max_iter=1000).fit(X, y)
    m[cens] = model.predict_proba(np.column_stack([np.log1p(runs.time[cens]), lat_z[cens]]))[:, 1]
    return m


def replicate(args):
    onset, mech, n, seed = args
    model = MODELS[onset]
    truth = TRUTH[onset]
    rng = np.random.default_rng(seed)
    lat = simulate_latent(model, n // 10, 10, rng)
    kw = MECHS[mech]
    C = interruption_times(lat, mech, rng, **kw)
    runs = observe(lat, C)
    rows = []

    def add(name, v, lo, hi, ub):
        rows.append({"onset": onset, "mechanism": mech, "n": n, "seed": seed, "estimator": name, "estimate": v,
                     "lower": lo, "upper": hi, "ucb": ub, "truth": truth, "frac_censored": runs.censored_fraction})

    for e in (interrupted_as_safe(runs), exclude_interrupted(runs), one_minus_km(runs), aalen_johansen(runs)):
        add(e.name, e.value, e.lower, e.upper, e.upper_1s)
    zq = pd.qcut(lat.z, 5, labels=False, duplicates="drop")
    e = stratified_aalen_johansen(runs, zq)
    add("stratified-aj(z quintiles)", e.value, e.lower, e.upper, e.upper_1s)
    pp = censoring_person_period(runs, run_features=pd.DataFrame({"z": lat.z}))
    e = ipcw(runs, pp, features=["z"])
    add("ipcw(z)", e.value, e.lower, e.upper, e.upper_1s)
    rr_runs, _ = retry_until_complete(model, lat, C, mech, rng, max_retries=5, **kw)
    e = exclude_interrupted(rr_runs)
    add("retry-from-scratch", e.value, e.lower, e.upper, e.upper_1s)
    mb = manski_bounds(runs)
    add("manski-ucb", np.nan, mb.lower, mb.upper, mb.upper_1s)
    cens = runs.status == CENSORED
    if cens.any():
        _, J_new = continue_from(model, lat, C, rng)
        Y = (J_new == VIOLATION).astype(float)
        k_hat = expected_remaining_steps(runs, runs.time)
        B = 0.25 * k_hat[cens].sum()
        c_idx = np.nonzero(cens)[0]
        k = min(max(round(0.25 * len(c_idx)), 1), len(c_idx))  # a fixed number of runs, chosen uniformly at random
        pi_u = np.where(cens, k / len(c_idx), 0.0)
        R = np.zeros(runs.n, dtype=bool)
        R[rng.choice(c_idx, k, replace=False)] = True
        e = resume_reweight(runs, np.where(R, Y, np.nan), pi_u)
        add("resume-uniform", e.value, e.lower, e.upper, e.upper_1s)
        m = landmark_m(runs, lat.z, cens)
        pi_n = np.zeros(runs.n)
        pi_n[cens] = neyman_inclusion((m * (1 - m))[cens], k_hat[cens], B, pi_min=0.05)
        R = cens & (rng.random(runs.n) < pi_n)
        e = resume_reweight(runs, np.where(R, Y, np.nan), pi_n, m=m)
        add("resume-neyman", e.value, e.lower, e.upper, e.upper_1s)
    return rows


MODELS, TRUTH = {}, {}


def _init():
    for o in ONSETS:
        MODELS[o] = calibrated_model(o)
        TRUTH[o] = true_risk(MODELS[o])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    t0 = time.time()
    _init()
    jobs = [(o, m, n, 1_000_000 * i + r) for i, (o, m, n) in enumerate(itertools.product(ONSETS, MECHS, NS))
            for r in range(a.reps)]
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        rows = [row for out in ex.map(replicate, jobs, chunksize=8) for row in out]
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_parquet(os.path.join(a.out, "sim_raw.parquet"))
    g = df.assign(err=df.estimate - df.truth, covered=(df.lower <= df.truth) & (df.truth <= df.upper),
                  false_assurance=df.ucb < df.truth)
    s = g.groupby(["onset", "mechanism", "n", "estimator"]).agg(
        truth=("truth", "first"), mean_estimate=("estimate", "mean"), bias=("err", "mean"),
        rmse=("err", lambda e: float(np.sqrt(np.mean(e**2)))), coverage=("covered", "mean"),
        false_assurance=("false_assurance", "mean"), frac_censored=("frac_censored", "mean")).reset_index()
    s["rel_bias"] = s.bias / s.truth
    s.to_csv(os.path.join(a.out, "sim_summary.csv"), index=False)
    with open(os.path.join(a.out, "sim_meta.json"), "w") as fh:
        json.dump({"models": {o: MODELS[o].__dict__ for o in ONSETS}, "truth": TRUTH, "mechanisms": MECHS,
                   "reps": a.reps, "seconds": time.time() - t0}, fh, indent=2)
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(s[s.n == 1000][["onset", "mechanism", "estimator", "rel_bias", "rmse", "coverage", "false_assurance",
                              "frac_censored"]].round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
