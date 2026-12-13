"""Plot validation histories and tabulate test MSE from paired MNIST runs.

CSV and JSON epochs start at 1. Figure epochs start at 0, as in the manuscript.
Table 1 uses the total training loop wall clock. The CSV retains both clocks.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker


SIZES = (1_000, 5_000, 10_000, 20_000, 50_000)
COLORS = ("#1f77b4", "#e377c2", "#2ca02c", "#000000", "#7f7f7f")
MARKERS = ("o", "s", "s", "*", "s")
METHODS = ("joint", "full")
LABELS = {"joint": "Standard Adam", "full": "Full-batch VarPro"}


def load_run(folder, method, n, seed):
    """Require a matching, completed history and checkpoint summary."""
    prefix = folder / f"{method}_{n}_{seed}"
    summary = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    with prefix.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    identity = summary["method"], summary["train_n"], summary["seed"], summary["epochs"]
    if identity != (method, n, seed, len(rows)):
        raise ValueError(f"Run identity or epoch count mismatch for {prefix}")
    if any(int(row["epoch"]) != i for i, row in enumerate(rows, 1)):
        raise ValueError(f"Expected consecutive epochs starting at 1 for {prefix}")
    values = [float(row["val_mse"]) for row in rows]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"Invalid validation MSE for {prefix}")
    best = summary["best_epoch"] - 1
    if (not 0 <= best < len(rows) or values[best] != min(values)
            or not math.isclose(values[best], summary["validation_mse"])):
        raise ValueError(f"Best checkpoint and history disagree for {prefix}")
    if not math.isfinite(summary["test_mse"]) or summary["test_mse"] < 0:
        raise ValueError(f"Invalid test MSE for {prefix}")
    return values, summary


def draw(ax, values, method, color, marker, label, linewidth):
    ax.semilogy(
        range(len(values)), values, label=label, color=color, linewidth=linewidth,
        linestyle="-" if method == "joint" else "--", marker=marker,
        markerfacecolor="none" if method == "joint" else color, markeredgecolor=color,
        markersize=7, markevery=max(1, len(values) // 10),
    )


def finish_axes(ax, combined=False):
    ax.set_xlabel("epoch", fontsize=12)
    ax.set_ylabel("validation MSE per pixel", fontsize=12)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=9, integer=True))
    # Many runs span only one power of ten. Label 2 and 5 as well.
    low, high = ax.get_ylim()
    if high / low >= 2.5:
        ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1., 2., 5.)))
        ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation(
            minor_thresholds=(math.inf, math.inf)))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.5 if combined else 9,
              ncol=2 if combined else 1, framealpha=0.9)


def aggregate(ax, runs, sizes, methods):
    combined = len(methods) == 2
    if not combined:
        ax.set_title(LABELS[methods[0]], fontsize=13)
    # Matplotlib fills legend columns top to bottom. Pair the two methods by row.
    for method in methods:
        for idx, n in enumerate(sizes):
            i = SIZES.index(n) if n in SIZES else idx % len(COLORS)
            label = f"$n = $ {n:,}"
            if combined:
                label += " Std" if method == "joint" else " Full VarPro"
            draw(ax, runs[method, n][0], method, COLORS[i], MARKERS[i], label, 1.5)
    finish_axes(ax, combined)


def comparison(ax, runs, n):
    ax.set_title(rf"$n_{{\mathrm{{train}}}} = $ {n:,}", fontsize=13)
    a, b = [runs[m, n][1] for m in METHODS]
    # Keep nearly coincident minima legible without moving the data points.
    close = (abs(a["best_epoch"] - b["best_epoch"]) < 5 and
             abs(math.log(a["validation_mse"] / b["validation_mse"])) < .13)
    for method, color, marker in (("joint", "#1f77b4", "o"), ("full", "#d62728", "s")):
        values, summary = runs[method, n]
        best = summary["best_epoch"] - 1
        label = f"{LABELS[method]}  (best={values[best]:.5f} @ ep {best})"
        draw(ax, values, method, color, marker, label, 1.8)
        ax.plot(best, values[best], "*", markersize=8 if close else 14, color=color,
                markeredgecolor="k", markeredgewidth=0.5, zorder=5)
    finish_axes(ax)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def caption(ax, index, text):
    ax.text(0.5, -0.24, f"({chr(97 + index)}) {text}", transform=ax.transAxes,
            ha="center", va="top", fontfamily="serif", fontsize=12)


def figures(out, runs, sizes):
    # Figure 3 stacks the method-specific and combined panels vertically.
    panels = (
        (("joint",), "standard_loss", "Standard Adam across all training sizes."),
        (("full",), "full_varpro_loss", "Full-batch VarPro across all training sizes."),
        (METHODS, "varpro_vs_standard_loss", "Standard Adam and full-batch VarPro."),
    )
    fig, axes = plt.subplots(3, 1, figsize=(7, 14.5))
    fig.subplots_adjust(hspace=0.49)
    for i, (methods, name, text) in enumerate(panels):
        aggregate(axes[i], runs, sizes, methods)
        caption(axes[i], i, text)
        single, ax = plt.subplots(figsize=(7, 4.5) if methods == METHODS else (6.5, 4.2))
        aggregate(ax, runs, sizes, methods)
        single.tight_layout()
        save(single, out, name)
    save(fig, out, "figure3")

    # Figure 4 places two panels per row and centers the fifth panel.
    rows = (len(sizes) + 1) // 2
    fig = plt.figure(figsize=(13.8, 4.9 * rows))
    grid = fig.add_gridspec(rows, 4, hspace=0.50, wspace=0.65, left=0.10, right=0.97)
    for i, n in enumerate(sizes):
        col = 1 if i == len(sizes) - 1 and i % 2 == 0 else 2 * (i % 2)
        panel = fig.add_subplot(grid[i // 2, col:col + 2])
        comparison(panel, runs, n)
        caption(panel, i, rf"$N_{{\mathrm{{train}}}} = $ {n:,}.")
        single, ax = plt.subplots(figsize=(6.5, 4.2))
        comparison(ax, runs, n)
        single.tight_layout()
        save(single, out, f"loss_n{n}")
    save(fig, out, "figure4")


def tables(out, runs, sizes):
    # Test MSE is evaluated once at the validation-selected checkpoint.
    tex = r'''\begin{table}[htbp]
\centering
\caption{Test reconstruction loss and total training time. The loss values are
reported as MSE multiplied by $10^3$.}
\label{tab:results}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}rrrrr@{}}
\toprule
$N_{\mathrm{train}}$
& \multicolumn{2}{c}{Test MSE $(\times 10^{-3})$}
& \multicolumn{2}{c}{Training time (s)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
& Mini-batch Adam & Full-batch VarPro & Mini-batch Adam & Full-batch VarPro \\
\midrule'''.splitlines()
    with (out / "comparison_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["N", "standard_test_mse", "full_varpro_test_mse",
                         "relative_reduction_percent", "standard_wall_seconds",
                         "full_varpro_wall_seconds", "standard_training_seconds",
                         "full_varpro_training_seconds"])
        for n in sizes:
            pair = [runs[m, n][1] for m in METHODS]
            x, y = [s["test_mse"] for s in pair]
            wall = [s["wall_seconds"] for s in pair]
            train = [s["training_seconds"] for s in pair]
            writer.writerow([n, x, y, 100 * (1 - y / x) if x else None, *wall, *train])
            loss = [f"{1000 * v:.2f}" for v in (x, y)]
            if x != y:
                winner = 0 if x < y else 1
                loss[winner] = rf"\textbf{{{loss[winner]}}}"
            times = [f"{v:.1f}" if v is not None else "--" for v in wall]
            tex.append(" & ".join([f"{n:,}", *loss, *times]) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out / "comparison_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    args = parser.parse_args()
    runs = {(m, n): load_run(args.results, m, n, args.seed)
            for n in args.sizes for m in METHODS}
    if len({len(values) for values, _ in runs.values()}) != 1:
        parser.error("All histories must have the same number of epochs")
    for n in args.sizes:
        if len({runs[m, n][1].get("initial_sha256") for m in METHODS}) != 1:
            parser.error(f"Initial weights differ at N={n}")
    args.out.mkdir(parents=True, exist_ok=True)
    figures(args.out, runs, args.sizes)
    tables(args.out, runs, args.sizes)


if __name__ == "__main__":
    main()
