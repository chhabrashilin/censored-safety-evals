"""Paper figures from results/*. Usage: python -I scripts/figures.py --results results --out paper/figures"""

from __future__ import annotations

import argparse
import json
import os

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
MECH_ORDER = ["api_error", "sandbox_crash", "time_limit", "token_budget", "struggle", "monitor_kill"]
MECH_LABEL = {"api_error": "API errors (random)", "sandbox_crash": "Sandbox crashes (transcript-driven)",
              "time_limit": "Wall-clock limit", "token_budget": "Token budget (hard cap)",
              "struggle": "Crashes before violations*", "monitor_kill": "Violation kills the run*"}
NONIGN = {"struggle", "monitor_kill"}


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def fig_length_risk(results, out):
    nat = json.load(open(os.path.join(results, "natural_censoring.json")))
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
        colors = [S2 if m in NONIGN else S1 for m in MECH_ORDER]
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
    d = s[s.estimator == "resume-uniform"]
    worst = 100 * d.rel_bias.abs().max()
    axes[0, -1].text(-55, y[1], f"all mechanisms\nwithin ±{worst:.1f}%", fontsize=8, color=INK, va="center")
    axes[0, 0].set_ylabel("Relative bias\n(% of true risk)", labelpad=8)
    axes[1, 0].set_ylabel("Failed 95% guarantees\n(% of evals with UCB < truth)", labelpad=8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=S1, label="Interruption explained by the transcript (ignorable)"),
                        Patch(color=S2, label="* Interruption caused by the unsafe behaviour (non-ignorable)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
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
    for ax, mech in zip(axes, ("monitor_kill", "sandbox_crash")):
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
    print("figures written to", a.out)



def fig_replication(results, out):
    p = os.path.join(results, "replication", "replication_test_tamper_summary.csv")
    if not os.path.exists(p):
        return
    s = pd.read_csv(p)
    main = pd.read_csv(os.path.join(results, "semisynthetic_test_tamper_summary.csv"))
    main.insert(0, "model", "Qwen3-Coder-480B (main)")
    s = pd.concat([main[main.estimator.isin(s.estimator.unique())], s])
    models = list(dict.fromkeys(s.model))
    series = [("harness-default", "Harness default", S2), ("aalen-johansen", "Aalen-Johansen", S3),
              ("resume-uniform", "Resume & reweight", S1)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, mech, title in zip(axes, ("api_error", "monitor_kill"),
                               ("Random API errors", "Violation kills the run")):
        for k, (est, lab, c) in enumerate(series):
            d = s[(s.mechanism == mech) & (s.estimator == est)].set_index("model").reindex(models)
            ax.scatter(100 * d.rel_bias, y + (k - 1) * 0.22, color=c, s=28, label=lab, zorder=3,
                       edgecolor="white", linewidth=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, models)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.55, 1.07))
    fig.supxlabel("Relative bias of the violation-rate estimate (% of true risk)", fontsize=8.5, color=INK2, y=-0.02)
    save(fig, out, "fig5_replication")



if __name__ == "__main__":
    main()
