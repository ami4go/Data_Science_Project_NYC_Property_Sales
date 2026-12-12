"""Step 9 - make ridge training tractable with row summaries, against uniform sampling.

Methods (rows sampled; all 525 columns kept fixed), each trained with the SAME ridge (same lam):
  * uniform   - m draws uniformly with replacement, each draw weight n/m (the baseline; Lecture 24)
  * leverage  - importance sampling by leverage scores of D = [A y] (Lecture 25: the least-squares
                sensitivities), approximated from a sketch: a sparse sketch S with one +-1 per
                column (Lecture 22) -> thin SVD of SD -> JL Gaussian projection (Lectures 18-19)
                for the row lengths; p_i = l_i / sum l, weights 1/(m p_i)
  * coreset   - sensitivity sampling: 5 rough models fitted on small uniform samples give
                s_i = max_t [ f_i(x_t) / F(P, x_t) + 1/n ];  p_i = s_i / S, weights 1/(m p_i)
At every size, every method is repeated 5 times with new seeds (sketch, rough models, sampling
and training all redone); medians with min-max ranges are reported. The train/test split is fixed
and the test set is only scored.
The samplers live in ml_sampling.py (uniform, leverage) and ml_coreset.py (coreset).
Writes reports/ml_scaling_runs.csv, ml_scaling_summary.csv, ml_scaling.md and figures f14-f19.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from common import INK, INK_2, MUTED, PROCESSED, REPORTS, SEED, SERIES, save, setup_style  # noqa: E402
from ml_common import F, draw, load_design, metrics, timed_fit  # noqa: E402
from ml_coreset import N_ROUGH, ROUGH_N, coreset_probs  # noqa: E402
from ml_sampling import leverage_probs, uniform_summary  # noqa: E402

SIZES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
REPS = 5
METHODS = ["uniform", "leverage", "coreset"]
LABEL = {"uniform": "Uniform sampling (baseline)", "leverage": "Leverage-score sampling",
         "coreset": "Sensitivity coreset"}
COLOR = {"uniform": "#9a9a92", "leverage": SERIES[0], "coreset": SERIES[1]}
FIG_W, FIG_H = 3.29, 2.3   # one report column (83.5 mm)


def run(Xtr, ytr, Xte, yte, x_star, lam, opt):
    n = Xtr.shape[0]
    norm_star = np.linalg.norm(x_star)
    Dtr = sp.hstack([Xtr, sp.csr_matrix(ytr.reshape(-1, 1))], format="csr")   # the data D = [A y]
    records, sens_keep = [], None
    for si, m in enumerate(SIZES):
        for rep in range(REPS):
            for mi, meth in enumerate(METHODS):
                rng = np.random.default_rng([SEED, si, rep, mi])
                t0 = time.perf_counter()
                extra = {}
                if meth == "uniform":
                    rows, w = uniform_summary(n, m, rng)
                elif meth == "leverage":
                    rows, w = draw(leverage_probs(Dtr, rng), m, rng)
                else:
                    p, s, alpha = coreset_probs(Xtr, ytr, lam, opt, rng)
                    rows, w = draw(p, m, rng)
                    extra = {"alpha_max": alpha, "S": s.sum()}
                    if m == 10_000 and rep == 0:
                        sens_keep = s
                t_build = time.perf_counter() - t0
                coef, t_train = timed_fit(Xtr[rows], ytr[rows], w, lam)
                te = metrics(Xte, yte, coef)
                records.append({
                    "method": meth, "m": m, "rep": rep, "distinct_rows": len(rows),
                    "test_rmse": te["rmse"], "test_r2": te["r2"],
                    "train_gap": F(Xtr, ytr, coef, lam) / opt - 1,
                    "test_gap": abs(F(Xte, yte, coef, lam) / opt - 1),
                    "param_diff": np.linalg.norm(coef - x_star) / norm_star,
                    "t_build": t_build, "t_train": t_train, "t_total": t_build + t_train, **extra})
            print(f"m = {m:>6,} rep {rep}: " + ", ".join(
                f"{r['method']} rmse {r['test_rmse']:.4f}" for r in records[-3:]), flush=True)
    return pd.DataFrame(records), sens_keep


def summarise(runs):
    cols = ["test_rmse", "test_r2", "train_gap", "test_gap", "param_diff", "t_build", "t_train", "t_total"]
    g = runs.groupby(["method", "m"])[cols]
    out = g.median().add_suffix("_med").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    return out.reset_index()


def curve(ax, summ, meth, col, **kw):
    d = summ[summ["method"] == meth].sort_values("m")
    med, lo, hi = d[col + "_med"], d[col + "_min"], d[col + "_max"]
    ax.errorbar(d["m"], med, yerr=[med - lo, hi - med], color=COLOR[meth], marker="o", ms=3, lw=1.2,
                capsize=2, elinewidth=0.8, label=kw.get("label", LABEL[meth]))


def axis_m(ax):
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [f"{m // 1000}K" for m in SIZES])
    ax.minorticks_off()
    ax.set_xlabel("Summary size m (rows kept, of 437,137)")


def log_axis(ax, which="y", fmt=lambda v: f"{v:g}"):
    """Log scale with plain-number labels (mathtext labels print raw with parse_math off)."""
    axis = ax.yaxis if which == "y" else ax.xaxis
    (ax.set_yscale if which == "y" else ax.set_xscale)("log")
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_formatter(NullFormatter())


def slope(summ, meth, col):
    d = summ[summ["method"] == meth].sort_values("m")
    return np.polyfit(np.log(d["m"]), np.log(d[col + "_med"]), 1)[0]


def figures(summ, full, sens):
    setup_style()
    # Plot 1 - test RMSE vs m
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for meth in METHODS:
        curve(ax, summ, meth, "test_rmse")
    ax.axhline(full["test_rmse"], color=INK, lw=0.9, ls="--", label=f"Full model ({full['test_rmse']:.4f})")
    axis_m(ax)
    ax.set_ylabel("Test RMSE (log price)")
    ax.legend(loc="upper right", fontsize=6)
    save(fig, "f14_plot1_test_rmse")

    # Plot 2 - time vs m
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H + 1.1))
    ax.axhline(full["t_full"], color=INK, lw=0.9, ls="--", label=f"T_full ({full['t_full']:.2f} s)")
    for meth, ls in [("leverage", "-"), ("coreset", "-")]:
        d = summ[summ["method"] == meth].sort_values("m")
        ax.plot(d["m"], d["t_total_med"], color=COLOR[meth], marker="o", ms=3, label=f"{LABEL[meth]}: T_build + T_train")
        ax.plot(d["m"], d["t_train_med"], color=COLOR[meth], marker="o", ms=3, ls=":", label=f"{LABEL[meth]}: T_train")
    d = summ[summ["method"] == "uniform"].sort_values("m")
    ax.plot(d["m"], d["t_total_med"], color=COLOR["uniform"], marker="o", ms=3, label="Uniform: T_build + T_train")
    axis_m(ax)
    log_axis(ax)
    ax.set_ylabel("Time (s, log scale)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=1, fontsize=6)
    save(fig, "f15_plot2_time")

    # sensitivity histogram (s_i / S on a log x-axis)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H * 0.85))
    q = sens / sens.sum()
    ax.hist(q, bins=np.logspace(np.log10(q.min()), np.log10(q.max()), 60), color=COLOR["coreset"])
    ax.axvline(1 / len(q), color=INK, lw=0.8, ls="--")
    ax.text(1 / len(q), ax.get_ylim()[1] * 0.92, "  uniform 1/n", fontsize=6, color=INK)
    log_axis(ax, "x", fmt=lambda v: f"{v:.0e}" if v in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3) else "")
    ax.set_xlabel("Sampling probability s_i / S (log scale)")
    ax.set_ylabel("Training points")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K")
    save(fig, "f16_sensitivity_hist")

    # Plots 3-5 - coreset vs uniform
    for name, col, ylab, ref in [
            ("f17_plot3_train_gap", "train_gap", "Train gap  F(P, y*) / opt - 1", None),
            ("f18_plot4_test_gap", "test_gap", "Test gap  |F(P_test, y*) / F(P, x*) - 1|", full["test_gap"]),
            ("f19_plot5_param_diff", "param_diff", "||y* - x*|| / ||x*||", None)]:
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        for meth in ["uniform", "coreset"]:
            curve(ax, summ, meth, col)
        if ref is not None:
            ax.axhline(ref, color=INK, lw=0.9, ls="--", label=f"Full model x* ({ref:.4f})")
        axis_m(ax)
        log_axis(ax)
        ax.set_ylabel(ylab)
        ax.legend(loc="upper right", fontsize=6)
        save(fig, name)


def main():
    Xtr, ytr, Xte, yte, _ = load_design()
    z = np.load(PROCESSED / "ml_full_ridge.npz")
    x_star, lam, t_full, opt = z["coef"], float(z["lam"]), float(z["t_full"]), float(z["opt"])
    full = {**{f"test_{k}": v for k, v in metrics(Xte, yte, x_star).items()}, "t_full": t_full,
            "test_gap": abs(F(Xte, yte, x_star, lam) / opt - 1)}
    runs, sens = run(Xtr, ytr, Xte, yte, x_star, lam, opt)
    summ = summarise(runs)
    runs.to_csv(REPORTS / "ml_scaling_runs.csv", index=False, float_format="%.6g")
    summ.to_csv(REPORTS / "ml_scaling_summary.csv", index=False, float_format="%.6g")
    figures(summ, full, sens)

    # ---------------------------------------------------------------- report
    q = sens / sens.sum()
    cor = runs[runs.method == "coreset"]
    lines = ["# Scaling ridge training with summaries (medians of 5 repetitions)", "",
             f"* Full model: test RMSE {full['test_rmse']:.4f}, test R2 {full['test_r2']:.4f}, "
             f"T_full = {t_full:.3f} s, opt = F(P, x*) = {opt:.5f}; its own test gap |F(P_test, x*)/opt - 1| "
             f"= {full['test_gap']:.4f}.",
             f"* Rough models (coreset): {N_ROUGH} ridge fits on uniform samples of {ROUGH_N:,} rows per repetition; "
             f"worst alpha_t = F(P, x_t)/opt: median {cor['alpha_max'].median():.3f}, range "
             f"{cor['alpha_max'].min():.3f}-{cor['alpha_max'].max():.3f}.",
             f"* Total sensitivity S = sum s_i: median {cor['S'].median():.2f} (range {cor['S'].min():.2f}-"
             f"{cor['S'].max():.2f}); n = {len(sens):,}.",
             f"* Sensitivity distribution (one run, m = 10K): s_i/S min {q.min():.2e}, median {np.median(q):.2e}, "
             f"99th pct {np.quantile(q, 0.99):.2e}, max {q.max():.2e}; uniform would be {1 / len(q):.2e}. "
             f"The top 1% of points carry {100 * np.sort(q)[-len(q) // 100:].sum():.1f}% of the probability.",
             f"* Log-log slopes vs m (median curves): train gap uniform {slope(summ, 'uniform', 'train_gap'):.2f}, "
             f"coreset {slope(summ, 'coreset', 'train_gap'):.2f}; parameter difference uniform "
             f"{slope(summ, 'uniform', 'param_diff'):.2f}, coreset {slope(summ, 'coreset', 'param_diff'):.2f}.",
             "", "## Medians by size", "",
             "| m | Method | Test RMSE | Test R2 | Train gap | Test gap | Param diff | T_build (s) | T_train (s) | Speed-up |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in summ.sort_values(["m", "method"]).iterrows():
        lines.append(f"| {r['m']:,} | {r['method']} | {r['test_rmse_med']:.4f} | {r['test_r2_med']:.4f} | "
                     f"{r['train_gap_med']:.4f} | {r['test_gap_med']:.4f} | {r['param_diff_med']:.4f} | "
                     f"{r['t_build_med']:.3f} | {r['t_train_med']:.3f} | {t_full / r['t_total_med']:.1f}x |")
    (REPORTS / "ml_scaling.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
