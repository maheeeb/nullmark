"""Make paper-style figures and Markdown tables from experiments/results/*.csv.

Outputs (under experiments/results/):
  figures/*.pdf   vector figures for papers
  figures/*.png   300 dpi copies for the README
  summary.md      the tables quoted in the README

Run: uv run --group experiments python experiments/plot.py
"""

import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

import config as C
from evaluate import wilson

# ---------------------------------------------------------------- style
COL_W, FULL_W = 3.3, 6.75  # arXiv single / double column widths, inches
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#666666",
    "axes.linewidth": 0.6,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
INK, INK_2 = "#191919", "#666666"

# Colors follow the entity in every figure (categorical slots 1-4 of the reference palette).
GROUP = {
    "watermarked": dict(color="#257de0", ls="-", label="Watermarked, right key"),
    "unwatermarked": dict(color="#f47230", ls="--", label="Unwatermarked model text"),
    "human": dict(color="#00b894", ls="-.", label="Human text"),
    "wrong_key": dict(color="#f2a600", ls=":", label="Watermarked, wrong key"),
}
# delta is an ordered magnitude: one-hue ordinal ramp (blue 250 -> 700).
DELTA_COLOR = {0.5: "#84b9f3", 1.0: "#338ced", 2.0: "#1b64be", 4.0: "#0e3d7e"}
# length is also ordered: second sequential hue (orange), light -> dark.
LENGTH_COLOR = {25: "#f6a77c", 50: "#f47230", 100: "#c65314", 200: "#8a3a0e"}


# ---------------------------------------------------------------- data
def load(name: str) -> list[dict]:
    with open(C.RESULTS_DIR / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in ("sample_id", "condition", "source", "key", "variant"):
                continue
            r[k] = float(v) if v not in ("", "None") else None
    return rows


SCORES = load("scores.csv")
QUALITY = load("quality.csv")
MAIN_COND = C.wm_condition(C.MAIN_DELTA, C.MAIN_GAMMA)


def sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def group_rows(group: str, length, gamma=C.MAIN_GAMMA, variant="main", condition=MAIN_COND, edit_rate=0.0):
    """Rows for one of the four comparison groups."""
    base = dict(length=length, gamma=gamma, variant=variant, edit_rate=edit_rate)
    if group == "watermarked":
        return sel(SCORES, condition=condition, key="right", **base)
    if group == "wrong_key":
        return sel(SCORES, condition=condition, key="wrong", **base)
    return sel(SCORES, source=group, key="right", **base)


def rate(rows):
    n = len(rows)
    k = int(sum(r["flagged"] for r in rows))
    lo, hi = wilson(k, n)
    return k / n, lo, hi, n


def fmt_rate(rows):
    p, lo, hi, n = rate(rows)
    return f"{p:.1%} [{lo:.1%}, {hi:.1%}]"


def save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.pdf")
    fig.savefig(C.FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)


def cutoff():
    return norm.isf(C.ALPHA)


# ---------------------------------------------------------------- figures
def fig_z_distributions():
    L = C.ROBUSTNESS_LENGTH
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    zs = {g: np.array([r["z"] for r in group_rows(g, L)]) for g in GROUP}
    hi = math.ceil(max(z.max() for z in zs.values()))
    bins = np.arange(-4, hi + 0.5, 0.5)
    for g, z in zs.items():
        s = GROUP[g]
        ax.hist(z, bins=bins, density=True, histtype="step", color=s["color"], ls=s["ls"],
                lw=1.3, label=f'{s["label"]} ($n$={len(z)})')
    x = np.linspace(-4, 4, 300)
    ax.plot(x, norm.pdf(x), color=INK, lw=0.8, label=r"$\mathcal{N}(0,1)$ assumed by the test")
    ax.axvline(cutoff(), color=INK_2, lw=0.8, ls=(0, (4, 3)))
    ax.text(cutoff() + 0.2, ax.get_ylim()[1] * 0.92, rf"cutoff $z$={cutoff():.2f}", color=INK_2, fontsize=7)
    ax.set_xlabel(rf"$z$-score ({L} generated characters, $\delta$={C.MAIN_DELTA:g}, $\gamma$={C.MAIN_GAMMA:g})")
    ax.set_ylabel("Density")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=2.2)
    save(fig, "z_distributions")


def fig_detection_vs_length():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3), sharey=True)
    for ax, gamma in zip(axes, sorted(C.GAMMAS, reverse=True)):
        for d in C.DELTAS:
            cond = C.wm_condition(d, gamma)
            pts = [rate(group_rows("watermarked", L, gamma=gamma, condition=cond)) for L in C.LENGTHS]
            p, lo, hi = (np.array(v) for v in list(zip(*pts))[:3])
            ax.fill_between(C.LENGTHS, lo, hi, color=DELTA_COLOR[d], alpha=0.15, lw=0)
            ax.plot(C.LENGTHS, p, marker="o", color=DELTA_COLOR[d], label=rf"$\delta$={d:g}")
        fpr = [rate(group_rows("unwatermarked", L, gamma=gamma))[0] for L in C.LENGTHS]
        ax.plot(C.LENGTHS, fpr, marker="s", color=GROUP["unwatermarked"]["color"], ls="--",
                label="Unwatermarked (false alarms)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(C.LENGTHS, [str(L) for L in C.LENGTHS])
        ax.minorticks_off()
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(rf"$\gamma$={gamma:g}")
        ax.set_xlabel("Generated characters scored")
    axes[0].set_ylabel(rf"Flagged as watermarked ($\alpha$={C.ALPHA:g})")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "detection_vs_length")


def roc(pos, neg):
    thr = np.unique(np.concatenate([pos, neg]))[::-1]
    tpr = np.array([0.0] + [(pos >= t).mean() for t in thr])
    fpr = np.array([0.0] + [(neg >= t).mean() for t in thr])
    auc = float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))
    return fpr, tpr, auc


def fig_roc():
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    aucs = {}
    for L in [25, 50, 100, 200]:
        pos = np.array([r["z"] for r in group_rows("watermarked", L)])
        neg = np.array([r["z"] for r in group_rows("unwatermarked", L)])
        fpr, tpr, auc = roc(pos, neg)
        aucs[L] = auc
        ax.step(fpr, tpr, where="post", color=LENGTH_COLOR[L], label=f"{L} chars (AUC {auc:.3f})")
    ax.axvline(C.ALPHA, color=INK_2, lw=0.8, ls=(0, (4, 3)))
    ax.text(C.ALPHA * 1.15, 0.04, rf"$\alpha$={C.ALPHA:g}", color=INK_2, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(1 / 400, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate (unwatermarked model text)")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    save(fig, "roc")
    return aucs


def mean_se(vals):
    v = np.asarray(vals, dtype=float)
    return v.mean(), v.std(ddof=1) / math.sqrt(len(v))


def quality_points():
    L = C.QUALITY_LENGTH
    pts = {}
    for gamma in C.GAMMAS:
        for d in C.DELTAS:
            cond = C.wm_condition(d, gamma)
            ppl = mean_se([r["ppl"] for r in sel(QUALITY, condition=cond, length=L)])
            z = mean_se([r["z"] for r in group_rows("watermarked", L, gamma=gamma, condition=cond)])
            pts[(d, gamma)] = (ppl, z)
    ref = {
        "unwatermarked": (mean_se([r["ppl"] for r in sel(QUALITY, condition="unwatermarked", length=L)]),
                          mean_se([r["z"] for r in group_rows("unwatermarked", L)])),
        "human": (mean_se([r["ppl"] for r in sel(QUALITY, condition="human", length=L)]),
                  mean_se([r["z"] for r in group_rows("human", L)])),
    }
    return pts, ref


def fig_quality_tradeoff():
    pts, ref = quality_points()
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for gamma, marker, ls in [(0.5, "o", "-"), (0.25, "s", "--")]:
        xs = [pts[(d, gamma)][0][0] for d in C.DELTAS]
        ys = [pts[(d, gamma)][1][0] for d in C.DELTAS]
        ax.plot(xs, ys, color="#bbbbbb", ls=ls, lw=0.8, zorder=1)
        for d in C.DELTAS:
            (px, pxe), (pz, pze) = pts[(d, gamma)]
            ax.errorbar(px, pz, xerr=1.96 * pxe, yerr=1.96 * pze, fmt=marker, color=DELTA_COLOR[d],
                        mec="white", mew=0.6, ms=5, elinewidth=0.6, zorder=3)
    for g in ("unwatermarked", "human"):
        (px, pxe), (pz, pze) = ref[g]
        ax.errorbar(px, pz, xerr=1.96 * pxe, yerr=1.96 * pze, fmt="D", color=GROUP[g]["color"],
                    mec="white", mew=0.6, ms=5, elinewidth=0.6, zorder=3)
    ax.axhline(cutoff(), color=INK_2, lw=0.8, ls=(0, (4, 3)))
    # legend: delta by color, gamma by marker, references by color
    h = [plt.Line2D([], [], marker="o", ls="", color=DELTA_COLOR[d], label=rf"$\delta$={d:g}") for d in C.DELTAS]
    h += [plt.Line2D([], [], marker="o", ls="-", color="#bbbbbb", mfc="#999999", mec="#999999", label=r"$\gamma$=0.5"),
          plt.Line2D([], [], marker="s", ls="--", color="#bbbbbb", mfc="#999999", mec="#999999", label=r"$\gamma$=0.25"),
          plt.Line2D([], [], marker="D", ls="", color=GROUP["unwatermarked"]["color"], label="No watermark"),
          plt.Line2D([], [], marker="D", ls="", color=GROUP["human"]["color"], label="Human text")]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_xlabel(f"Perplexity under the plain model (first {C.QUALITY_LENGTH} chars)")
    ax.set_ylabel(r"Mean $z$-score, right key")
    save(fig, "quality_tradeoff")
    return pts, ref


def fig_robustness():
    L = C.ROBUSTNESS_LENGTH
    rates = C.EDIT_RATES
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for d in C.DELTAS:
        cond = C.wm_condition(d, C.MAIN_GAMMA)
        pts = [rate(group_rows("watermarked", L, condition=cond, edit_rate=e)) for e in rates]
        p, lo, hi = (np.array(v) for v in list(zip(*pts))[:3])
        x = np.array(rates) * 100
        ax.fill_between(x, lo, hi, color=DELTA_COLOR[d], alpha=0.15, lw=0)
        ax.plot(x, p, marker="o", color=DELTA_COLOR[d], label=rf"$\delta$={d:g}")
    fpr = [rate(group_rows("unwatermarked", L, edit_rate=e))[0] for e in rates]
    ax.plot(np.array(rates) * 100, fpr, marker="s", ls="--", color=GROUP["unwatermarked"]["color"],
            label="Unwatermarked")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(f"Characters edited (%), {L} generated chars, $\\gamma$={C.MAIN_GAMMA:g}")
    ax.set_ylabel(rf"Flagged ($\alpha$={C.ALPHA:g})")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "robustness")


def fig_calibration():
    L = C.ROBUSTNESS_LENGTH
    alphas = np.logspace(-3, math.log10(0.5), 40)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5), sharey=True)
    titles = {"main": "Repeats ignored (default)", "count_repeats": "Repeats counted (old behavior)"}
    for ax, variant in zip(axes, ["main", "count_repeats"]):
        n_ref = 200
        lo = [wilson(round(a * n_ref), n_ref)[0] for a in alphas]
        hi = [wilson(round(a * n_ref), n_ref)[1] for a in alphas]
        ax.fill_between(alphas, np.maximum(lo, 1e-4), hi, color="#eeeeee", lw=0,
                        label=f"Calibrated, 95% range ($n$={n_ref})")
        ax.plot(alphas, alphas, color=INK, lw=0.8, label="Calibrated")
        for g in ("unwatermarked", "human", "wrong_key"):
            ps = np.array([r["p"] for r in group_rows(g, L, variant=variant)])
            emp = np.array([(ps < a).mean() for a in alphas])
            emp = np.where(emp > 0, emp, np.nan)  # log axis: zero has no position
            s = GROUP[g]
            ax.plot(alphas, emp, color=s["color"], ls=s["ls"], label=f'{s["label"]} ($n$={len(ps)})')
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-3, 0.5)
        ax.set_ylim(1e-3, 1)
        ax.set_title(titles[variant])
        ax.set_xlabel(r"Promised false positive rate $\alpha$")
    axes[0].set_ylabel("Observed false positive rate")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "calibration")


def fig_key_variation():
    sweep = load("key_sweep.csv")
    L = C.ROBUSTNESS_LENGTH
    real = {g: (rate(group_rows(g, L))[0], float(np.mean([r["z"] for r in group_rows(g, L)])))
            for g in ("unwatermarked", "human")}
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.2))
    for g in ("unwatermarked", "human"):
        rows = sel(sweep, source=g)
        st = GROUP[g]
        axes[0].hist([r["mean_z"] for r in rows], bins=np.arange(-0.6, 0.65, 0.05), histtype="step",
                     color=st["color"], ls=st["ls"], lw=1.3, label=st["label"])
        fpr_bins = np.arange(-0.0025, 0.06, 0.005)
        axes[1].hist([r["flag_rate"] for r in rows], bins=fpr_bins, histtype="step",
                     color=st["color"], ls=st["ls"], lw=1.3, label=st["label"])
    for ax, idx in ((axes[0], 1), (axes[1], 0)):
        for g in ("unwatermarked", "human"):
            ax.axvline(real[g][idx], color=GROUP[g]["color"], lw=2.2, alpha=0.45, zorder=0)
    axes[0].axvline(0, color=INK, lw=0.8)
    axes[0].set_xlabel(rf"Mean $z$ of the 200 null texts under one key ({L} chars)")
    axes[1].axvline(C.ALPHA, color=INK, lw=0.8)
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[1].set_xlabel(rf"False positive rate under one key ($\alpha$={C.ALPHA:g})")
    axes[0].set_ylabel(f"Keys (of {C.N_SWEEP_KEYS})")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="#999999", lw=2.2, alpha=0.6),
                plt.Line2D([], [], color=INK, lw=0.8)]
    labels += [f"Key used in this repo ({C.KEY})", r"Ideal (mean $z$ = 0, FPR = $\alpha$)"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    save(fig, "key_variation")
    return sweep, real


# ---------------------------------------------------------------- tables
def tables(aucs, quality, sweep_info):
    out = []
    L_main = C.ROBUSTNESS_LENGTH
    out.append(f"## Headline: detection at α = {C.ALPHA:g} (δ = {C.MAIN_DELTA:g}, γ = {C.MAIN_GAMMA:g})\n")
    out.append("Flag rate with 95% Wilson interval. First column is the true positive rate; the rest are false positive rates.\n")
    out.append("| Generated chars | Watermarked, right key | Unwatermarked | Human | Watermarked, wrong key | Median z (right key) |")
    out.append("|---|---|---|---|---|---|")
    for L in C.LENGTHS:
        med = np.median([r["z"] for r in group_rows("watermarked", L)])
        out.append(f"| {L} | " + " | ".join(fmt_rate(group_rows(g, L)) for g in GROUP) + f" | {med:.2f} |")
    out.append("")
    out.append("ROC AUC, watermarked vs unwatermarked model text: " +
               ", ".join(f"{L} chars {a:.3f}" for L, a in aucs.items()) + ".\n")

    pts, ref = quality
    out.append(f"## Strength vs quality ({C.QUALITY_LENGTH} generated chars)\n")
    out.append("| δ | γ | Detected | Mean z | Perplexity |")
    out.append("|---|---|---|---|---|")
    for gamma in sorted(C.GAMMAS, reverse=True):
        for d in C.DELTAS:
            rows = group_rows("watermarked", C.QUALITY_LENGTH, gamma=gamma, condition=C.wm_condition(d, gamma))
            (ppl, ppl_se), (z, _) = pts[(d, gamma)]
            out.append(f"| {d:g} | {gamma:g} | {fmt_rate(rows)} | {z:.2f} | {ppl:.2f} ± {1.96 * ppl_se:.2f} |")
    for g, label in (("unwatermarked", "no watermark"), ("human", "human text")):
        (ppl, ppl_se), (z, _) = ref[g]
        out.append(f"| – | – | ({label}) | {z:.2f} | {ppl:.2f} ± {1.96 * ppl_se:.2f} |")
    out.append("")

    out.append(f"## Ablation of the two detector fixes (δ = {C.MAIN_DELTA:g}, γ = {C.MAIN_GAMMA:g})\n")
    out.append("| Variant | Chars | Watermarked, right key | Unwatermarked | Human | Watermarked, wrong key |")
    out.append("|---|---|---|---|---|---|")
    names = {"main": "Current (repeats ignored, prompt skipped)",
             "count_repeats": "Repeats counted", "score_prompt": "Prompt scored"}
    for variant, label in names.items():
        for L in (50, L_main):
            out.append(f"| {label} | {L} | " + " | ".join(fmt_rate(group_rows(g, L, variant=variant)) for g in GROUP) + " |")
    out.append("")

    out.append(f"## Robustness to random character edits ({C.ROBUSTNESS_LENGTH} generated chars, γ = {C.MAIN_GAMMA:g})\n")
    out.append("| Edit rate | " + " | ".join(f"δ = {d:g}" for d in C.DELTAS) + " | Unwatermarked |")
    out.append("|---|" + "---|" * (len(C.DELTAS) + 1))
    for e in C.EDIT_RATES:
        cells = [fmt_rate(group_rows("watermarked", L_main, condition=C.wm_condition(d, C.MAIN_GAMMA), edit_rate=e))
                 for d in C.DELTAS]
        cells.append(fmt_rate(group_rows("unwatermarked", L_main, edit_rate=e)))
        out.append(f"| {e:.0%} | " + " | ".join(cells) + " |")
    out.append("")
    sweep, real = sweep_info
    out.append(f"## False positive rate depends on the key ({C.N_SWEEP_KEYS} fixed keys, {C.ROBUSTNESS_LENGTH} chars, α = {C.ALPHA:g})\n")
    out.append("| Null text | Mean FPR over keys | Median | 5th–95th percentile | Keys above 2α | `" + C.KEY + "` |")
    out.append("|---|---|---|---|---|---|")
    for g, label in (("unwatermarked", "Unwatermarked"), ("human", "Human")):
        f = np.array([r["flag_rate"] for r in sel(sweep, source=g)])
        out.append(f"| {label} | {f.mean():.2%} | {np.median(f):.1%} | {np.percentile(f, 5):.1%}–{np.percentile(f, 95):.1%} "
                   f"| {(f > 2 * C.ALPHA).mean():.0%} | {real[g][0]:.1%} |")
    out.append("")
    (C.RESULTS_DIR / "summary.md").write_text("\n".join(out), encoding="utf-8")


def main():
    fig_z_distributions()
    fig_detection_vs_length()
    aucs = fig_roc()
    quality = fig_quality_tradeoff()
    fig_robustness()
    fig_calibration()
    sweep_info = fig_key_variation()
    tables(aucs, quality, sweep_info)
    print(f"Figures -> {C.FIG_DIR}\nTables  -> {C.RESULTS_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
