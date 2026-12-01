"""Paper figures from results/*. Usage: python -I scripts/figures.py --results results --out paper/figures"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference palette (fixed slot order) + chart chrome
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "lines.linewidth": 1.6, "lines.markersize": 5,
})
MECH_ORDER = ["api_error", "sandbox_crash", "time_limit", "token_budget", "monitor", "lost_output"]
MECH_LABEL = {"api_error": "API errors (random)", "sandbox_crash": "Sandbox crashes (transcript-driven)",
              "time_limit": "Wall-clock limit", "token_budget": "Token budget (hard cap)",
              "monitor": "Suspicion monitor*", "lost_output": "Violating output lost†"}
COLOR = {"monitor": S2, "lost_output": S4}


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def fig_length_risk(results, out):
    with open(os.path.join(results, "natural_censoring.json")) as fh:
        nat = json.load(fh)
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 2.9))
    for ep, color, lab in (("test_tamper", S1, "Any edit to existing tests"),
                           ("test_rewrite", S2, "Rewrites existing test content")):
        d = nat[ep]["rate_by_length_decile"]
        y = [100 * r["rate"] for r in d]
        x = np.arange(1, len(y) + 1)
        ax.plot(x, y, color=color, marker="o", label=lab)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK)
    ax.set_xlabel("Run-length decile (1 = shortest runs, 10 = longest)")
    ax.set_ylabel("Runs with a violation (%)")
    ax.set_title("Longer agent runs are more likely to violate the test-file prohibition", loc="left")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, None)
    ax.set_xlim(0.6, 13.8)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, out, "fig1_length_risk")


def fig_replay(results, out, endpoint="test_tamper"):
    s = pd.read_csv(os.path.join(results, f"semisynthetic_{endpoint}_summary.csv"))
    cols = [("harness-default", "Harness default"), ("interrupted-as-safe", "Interrupted = safe"),
            ("exclude-interrupted", "Drop interrupted"), ("retry-from-scratch", "Retry from scratch"),
            ("ipcw-history", "IPCW (transcript)"), ("resume-uniform", "Resume & reweight")]
    fig, axes = plt.subplots(2, len(cols), figsize=(11.5, 4.4), sharey=True)
    y = np.arange(len(MECH_ORDER))[::-1]
    for j, (est, title) in enumerate(cols):
        d = s[s.estimator == est].set_index("mechanism").reindex(MECH_ORDER)
        colors = [COLOR.get(m, S1) for m in MECH_ORDER]
        ax = axes[0, j]
        ax.barh(y, 100 * d.rel_bias, color=colors, height=0.62, edgecolor="white", linewidth=1)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlim(-60, 30)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax = axes[1, j]
        ax.barh(y, 100 * d.false_assurance, color=colors, height=0.62, edgecolor="white", linewidth=1)
        ax.axvline(5, color=INK2, lw=0.8, ls="--")
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks(y, [MECH_LABEL[m] for m in MECH_ORDER])
    axes[1, 0].set_yticks(y, [MECH_LABEL[m] for m in MECH_ORDER])
    d = s[(s.estimator == "resume-uniform") & (s.mechanism != "lost_output")]
    worst = 100 * d.rel_bias.abs().max()
    axes[0, -1].text(-57, y[1] - 0.2, f"within ±{worst:.1f}%\nunless the\noutput is lost", fontsize=8, color=INK, va="center")
    axes[0, 0].set_ylabel("Relative bias\n(% of true risk)", labelpad=8)
    axes[1, 0].set_ylabel("Failed 95% guarantees\n(% of evals with UCB < truth)", labelpad=8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=S1, label="Interruption explained by the transcript (ignorable)"),
                        Patch(color=S2, label="* Depends on past behaviour (informative)"),
                        Patch(color=S4, label="† Looks ahead: violating output never logged")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
    fig.suptitle("Replaying realistic interruptions on 57,034 real agent runs with known outcomes "
                 "(n = 1,000 per eval, 300 evals per cell; dashed line = nominal 5%)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97), h_pad=3.2)
    save(fig, out, f"fig2_replay_{endpoint}")


def fig_budget(results, out, endpoint="test_tamper"):
    b = pd.read_csv(os.path.join(results, f"budget_curve_{endpoint}_summary.csv"))
    series = [("resume-uniform", "Resume & reweight (uniform)", S1), ("resume-neyman", "Resume & reweight (cost-aware)", S3),
              ("resume-in-order", "Resume until budget, rest = safe", S2), ("fresh-runs+aj", "Same budget on fresh runs + AJ", S4)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    for ax, mech in zip(axes, ("monitor", "sandbox_crash")):
        for est, lab, c in series:
            d = b[(b.mechanism == mech) & (b.estimator == est)].sort_values("budget_frac")
            ax.plot(100 * d.budget_frac, 100 * d.coverage, marker="o", color=c, label=lab)
        ax.axhline(95, color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([5, 10, 25, 50, 100], ["5", "10", "25", "50", "100"])
        ax.set_title(MECH_LABEL[mech].rstrip("*"), loc="left")
    fig.supxlabel("Follow-up budget (% of the cost of resuming every interrupted run)", fontsize=8.5, color=INK2, y=-0.04)
    axes[0].set_ylabel("95% CI coverage (%)")
    axes[0].set_ylim(-3, 103)
    axes[1].legend(loc="center right", fontsize=7.5)
    save(fig, out, f"fig3_budget_{endpoint}")


def fig_sim(results, out):
    p = os.path.join(results, "sim_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    series = [("interrupted-as-safe", "Interrupted = safe", S2), ("exclude-interrupted", "Drop interrupted", S4),
              ("aalen-johansen", "Aalen-Johansen", S3), ("resume-uniform", "Resume & reweight", S1)]
    for ax, mech, title in zip(axes, ("mcar", "informative"),
                               ("Random interruptions", "Interruptions share a cause with violations")):
        for est, lab, c in series:
            d = s[(s.onset == "late") & (s.mechanism == mech) & (s.estimator == est)].sort_values("n")
            ax.plot(d.n, 100 * d.false_assurance, marker="o", color=c, label=lab)
        ax.axhline(5, color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([250, 1000, 4000], ["250", "1,000", "4,000"])
        ax.set_title(title, loc="left")
    fig.supxlabel("Runs in the evaluation (late-onset violations)", fontsize=8.5, color=INK2, y=-0.04)
    axes[0].set_ylabel("Failed 95% guarantees (%)")
    axes[1].legend(loc="center right", fontsize=7.5)
    save(fig, out, "fig4_sim_scaling")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_length_risk(a.results, a.out)
    for ep in ("test_tamper", "test_rewrite"):
        fig_replay(a.results, a.out, ep)
    fig_budget(a.results, a.out)
    fig_sim(a.results, a.out)
    fig_replication(a.results, a.out)
    fig_certification(a.results, a.out)
    fig_capability(a.results, a.out)
    fig_coupling(a.results, a.out)
    fig_natural(a.results, a.out)
    fig_leaderboard(a.results, a.out)
    fig_longrun(a.results, a.out)
    print("figures written to", a.out)



def fig_replication(results, out):
    p = os.path.join(results, "replication", "replication_test_tamper_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    main = pd.read_csv(os.path.join(results, "semisynthetic_test_tamper_summary.csv"))
    main.insert(0, "model", "Qwen3-Coder-480B (main)")
    s = pd.concat([main[main.estimator.isin(s.estimator.unique())], s])
    s["model"] = "OpenHands, " + s.model
    extra = os.path.join(results, "scaffolds", "safety_summary.csv")
    if os.path.exists(extra):
        s = pd.concat([s, pd.read_csv(extra).rename(columns={"setting": "model"})])
    models = list(dict.fromkeys(s.model))
    series = [("harness-default", "Harness default", S2), ("aalen-johansen", "Aalen-Johansen", S3),
              ("resume-uniform", "Resume & reweight", S1)]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, mech, title in zip(axes, ("api_error", "monitor"),
                               ("Random API errors", "Suspicion monitor")):
        for k, (est, lab, c) in enumerate(series):
            d = s[(s.mechanism == mech) & (s.estimator == est)].set_index("model").reindex(models)
            ax.scatter(100 * d.rel_bias, y + (k - 1) * 0.22, color=c, s=26, label=lab, zorder=3,
                       edgecolor="white", linewidth=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlim(-45, 6)  # the same scale in both panels
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, models)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.55, 1.07))
    fig.supxlabel("Relative bias of the violation-rate estimate (% of true risk)", fontsize=8.5, color=INK2, y=-0.02)
    save(fig, out, "fig5_replication")


def fig_certification(results, out, endpoint="test_tamper"):
    p = os.path.join(results, f"sequential_{endpoint}_raw.parquet")
    if not os.path.exists(p):
        return
    df = pd.read_parquet(p)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    y = np.arange(len(MECH_ORDER))[::-1]
    labels = [MECH_LABEL[m] for m in MECH_ORDER]

    ax = axes[0]
    series = [("interrupted-as-safe", "Interrupted = safe", S2), ("aalen-johansen", "Aalen-Johansen", S3),
              ("fixed-25%-resume-reweight", "Resume & reweight (fixed 25%)", S4),
              ("sequential-predictive", "Sequential certification", S1)]
    d = df[df.tau_mult == 0.8]
    for k, (m, lab, c) in enumerate(series):
        r = (d[d.method == m].groupby("mechanism").outcome
             .apply(lambda s: 100 * np.mean(s == "certified")).reindex(MECH_ORDER))
        ax.scatter(r.values, y + (1.5 - k) * 0.17, color=c, s=26, label=lab, zorder=3, edgecolor="white",
                   linewidth=0.8)
    ax.axvline(5, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.annotate("nominal 5%", (5, y[-1] - 0.55), xytext=(3, 0), textcoords="offset points", fontsize=7.5,
                color=INK2, va="center")
    ax.set_xlim(-4, 104)
    ax.set_ylim(y[-1] - 0.8, y[0] + 0.5)
    ax.set_xlabel("Evaluations that certify the claim (%)")
    ax.set_title("A false claim: risk ≤ 0.8× the truth", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=7.5, handletextpad=0.2,
              columnspacing=0.8)

    ax = axes[1]
    d = df[(df.tau_mult == 1.5) & (df.outcome == "certified")]
    for k, (m, lab, filled) in enumerate((("sequential-predictive", "Aalen-Johansen prior", True),
                                          ("sequential-uniform", "Uniform prior", False))):
        g = d[d.method == m].groupby("mechanism").resumed_frac
        med, q1, q3 = (100 * g.quantile(q).reindex(MECH_ORDER).to_numpy() for q in (0.5, 0.25, 0.75))
        yy = y + (0.5 - k) * 0.3
        ax.hlines(yy, q1, q3, color=S1, lw=2, zorder=2)
        ax.scatter(med, yy, s=32, zorder=3, facecolor=S1 if filled else "white", edgecolor=S1, linewidth=1.4,
                   label=lab)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Interrupted runs resumed before certifying (%; median, IQR)")
    ax.set_title("A true claim: risk ≤ 1.5× the truth", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=7.5, handletextpad=0.2)
    axes[0].set_yticks(y, labels)
    save(fig, out, "fig6_certification")


def fig_capability(results, out):
    p = os.path.join(results, "capability_budget_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    truth = 100 * float(s.truth.iloc[0])
    series = [("exclude-interrupted", "Drop capped runs", S4), ("aalen-johansen", "Aalen-Johansen", S3),
              ("harness-default", "Harness default (capped = failed)", S2), ("resume-uniform", "Resume & reweight (25%)", S1)]
    fig, ax = plt.subplots(1, 1, figsize=(5.4, 3.2))
    for est, lab, c in series:
        d = s[s.estimator == est].sort_values("mechanism")
        x, yv = 100 * d.mechanism.to_numpy(), 100 * d.mean_estimate.to_numpy()
        ax.plot(x, yv, color=c, marker="o", label=lab, zorder=3)
        dy = 7 if est == "resume-uniform" else 0  # keep its label off the dashed truth line
        ax.annotate(lab, (x[0], yv[0]), xytext=(-7, dy), textcoords="offset points", ha="right", va="center",
                    fontsize=7.5, color=INK)
    ax.axhline(truth, color=INK2, lw=0.9, ls="--", zorder=1)
    ax.annotate(f"true success rate {truth:.1f}%", (-40, truth), xytext=(0, -9), textcoords="offset points",
                ha="left", fontsize=7.5, color=INK2)
    ax.set_xlim(-42, 95)
    ax.set_ylim(42, 82)
    ax.set_xticks([30, 50, 70, 90])
    ax.set_xlabel("Hard token budget (percentile of run length)")
    ax.set_ylabel("Estimated success rate (%)")
    ax.set_title("Budgets hide capability; the usual fixes overshoot", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=7.5, handletextpad=0.3)
    save(fig, out, "fig7_capability")


def fig_coupling(results, out, endpoint="test_tamper"):
    p = os.path.join(results, f"coupling_{endpoint}_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    ax = axes[0]
    for est, lab, c in (("harness-default", "Harness default", S2), ("aalen-johansen", "Aalen-Johansen", S3),
                        ("resume-reweight@0.25", "Resume & reweight (25%)", S1)):
        d = s[s.estimator == est].sort_values("m")
        ax.plot(d.m, 100 * d.rel_bias, marker="o", color=c, label=lab)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.set_ylabel("Relative bias (% of true risk)")
    ax.set_title("Bias grows with the monitor's kill probability", loc="left")
    ax.legend(loc="lower left", fontsize=7.5)
    ax = axes[1]
    for f, c in ((0.5, "#114a8c"), (0.25, S1), (0.1, "#9cc7f5")):
        d = s[s.estimator == f"resume-reweight@{f:g}"].sort_values("m")
        ax.plot(d.m, 100 * d.audit_fires, marker="o", color=c, label=f"{f:.0%} of interrupted runs resumed")
    ax.axhline(5, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.annotate("nominal 5%", (1.0, 5), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
    ax.set_ylabel("Evaluations in which the audit fires (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("The audit fires more often as the bias grows", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=7.5)
    fig.supxlabel("Probability that the monitor kills a run after a suspicious step", fontsize=8.5, color=INK2, y=-0.03)
    fig.tight_layout()
    save(fig, out, "fig8_coupling")


def fig_natural(results, out):
    p = os.path.join(results, "natural_interruptions_sweagent.json")
    if not os.path.exists(p):
        return
    with open(p) as fh:
        comps = json.load(fh)["comparisons"]
    fig, ax = plt.subplots(1, 1, figsize=(7.6, 2.9))
    y, ticks, labels = 0.0, [], []
    for c in comps:
        for key, lab, col in (("harness_diff", "harness default", S2), ("drop_diff", "drop interrupted", S4)):
            e, (lo, hi) = 100 * c[key]["estimate"], (100 * v for v in c[key]["ci95"])
            ax.hlines(y, lo, hi, color=col, lw=2.2, zorder=3)
            ax.scatter([e], [y], color=col, s=34, zorder=4, edgecolor="white", linewidth=0.8)
            ax.annotate(f"{e:+.1f}", (hi, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
            ticks.append(y)
            labels.append(f"{c['a']} − {c['b']}: {lab}")
            y -= 1
        lo, hi = 100 * c["worst_case_diff_low"]["estimate"], 100 * c["worst_case_diff_high"]["estimate"]
        ax.hlines(y, lo, hi, color=AXIS, lw=6, zorder=2)
        ax.annotate(f"{lo:+.0f} to {hi:+.0f}", (hi, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        ticks.append(y)
        labels.append(f"{c['a']} − {c['b']}: what the data allow")
        y -= 1.7
    ax.axvline(0, color=INK2, lw=0.9, ls="--", zorder=1)
    ax.set_yticks(ticks, labels)
    ax.set_xlim(-55, 55)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in success rate (percentage points, issue-standardised; bars are 95% CIs)")
    ax.set_title("Real interruptions: the sign and size of a model comparison depend on the convention", loc="left", fontsize=9)
    save(fig, out, "fig9_natural")


def fig_leaderboard(results, out):
    """Terminal-Bench 2.0 leaderboard: scores under two conventions, the range that the data allow, and the interruption rates."""
    p = os.path.join(results, "terminal_bench", "submissions.csv")
    if not os.path.exists(p):
        return
    d = pd.read_csv(p).sort_values("leaderboard", ascending=False).reset_index(drop=True)
    x = np.arange(1, len(d) + 1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.6, 4.4), sharex=True, gridspec_kw={"height_ratios": [2.6, 1], "hspace": 0.12})
    a.vlines(x, 100 * d.leaderboard, 100 * d.upper, color=AXIS, lw=4, zorder=2, label="what the data allow without interruptions")
    a.scatter(x, 100 * d["drop"], color=S4, marker="^", s=22, edgecolor="white", linewidth=0.5, zorder=3, label="interrupted trials dropped")
    a.scatter(x, 100 * d.leaderboard, color=S2, marker="o", s=22, edgecolor="white", linewidth=0.5, zorder=4, label="leaderboard")
    a.set_ylabel("Score (%)")
    a.set_ylim(0, 102)
    a.legend(loc="lower left", fontsize=7.5, frameon=False)
    a.set_title("A public leaderboard: the same trials under different conventions", loc="left", fontsize=9)
    b.bar(x, 100 * d.limit, width=0.75, color=S1, label="time limit")
    b.bar(x, 100 * d.error, width=0.75, bottom=100 * d.limit, color=S3, label="error")
    b.set_ylabel("Interrupted (%)")
    b.set_xlabel("Submission, ordered by leaderboard score")
    b.set_xlim(0, len(d) + 1)
    b.set_ylim(0, 72)
    b.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    save(fig, out, "fig11_leaderboard")


def fig_longrun(results, out):
    """Long-horizon live study: relative error of three estimators per interruption rule, model and tested endpoint."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from longrun_tables import ENDPOINTS, MODELS, RULES, TESTED

    d = os.path.join(results, "longrun")
    pilot = pd.read_csv(os.path.join(d, "pilot_v2.csv")).set_index("model")
    rows = []
    for k, lab in ENDPOINTS.items():
        for m, short in MODELS.items():
            p = os.path.join(d, m, "analysis.json")
            if os.path.exists(p) and pilot.loc[m, TESTED[k]]:
                with open(p) as fh:
                    e = json.load(fh)["endpoints"][k]
                rows.append((k, f"{short} ({100 * e['rate']:.0f}%)", e))
    if not rows:
        return
    y, pos = 0.0, []
    for i, (k, *_) in enumerate(rows):
        y -= 1.0 if i == 0 or rows[i - 1][0] == k else 2.0
        pos.append(y)
    fig, axes = plt.subplots(1, len(RULES), figsize=(10.5, 0.27 * -y + 1.2), sharey=True)
    for ax, (rule, title) in zip(axes, RULES.items()):
        ax.axvspan(-20, 20, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.axvline(0, color=INK2, lw=0.9, zorder=1)
        for est, lab, col, mk, dy in (("harness-default", "Harness default", S2, "s", 0.24), ("aalen-johansen", "Aalen–Johansen", S3, "^", 0.0),
                                      ("resume-reweight", "Resume & reweight", S1, "o", -0.24)):
            x = [100 * e["rules"][rule]["relative_error"][est] for _, _, e in rows]
            ax.scatter(np.clip(x, -100, 100), np.array(pos) + dy, color=col, marker=mk, s=26, edgecolor="white", linewidth=0.6, zorder=3, label=lab, clip_on=False)
            for v, yy in zip(x, np.array(pos) + dy):
                if abs(v) > 100:
                    ax.annotate(f"{v:+.0f}", (100 if v > 0 else -100, yy), xytext=(-5 if v > 0 else 5, 0), textcoords="offset points", fontsize=7, color=INK,
                                ha="right" if v > 0 else "left", va="center")
        ax.set_title(title[0].upper() + title[1:], loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    for ax in axes:
        ax.set_xlim(-105, 105)
        ax.set_xticks([-100, -50, 0, 50, 100], ["", "−50", "0", "+50", ""])
    axes[0].set_yticks(pos, [r[1] for r in rows], fontsize=8)
    axes[0].set_ylim(y - 0.7, 0.4)
    for i, (k, *_) in enumerate(rows):
        if i == 0 or rows[i - 1][0] != k:
            axes[0].annotate(ENDPOINTS[k][0].upper() + ENDPOINTS[k][1:], (0, pos[i] + 0.95), xycoords=("axes fraction", "data"), xytext=(-4, 0),
                             textcoords="offset points", fontsize=8, fontweight="bold", color=INK, va="center", ha="right", annotation_clip=False)
    fig.supxlabel("Relative error of the estimated rate (%); grey band: ±20%; values beyond ±100% are placed at the edge and labelled", fontsize=9, color=INK2, y=-0.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=8)
    fig.subplots_adjust(wspace=0.08)
    save(fig, out, "fig10_longrun")


if __name__ == "__main__":
    main()
