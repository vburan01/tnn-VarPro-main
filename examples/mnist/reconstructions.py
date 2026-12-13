"""Rebuild the report's MNIST appendix from the full-batch run artifacts.

Run from the repository root. The eight examples match plot_reconstructions.py.
Row scores use the full test-set evaluation already saved at each selected epoch.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from examples.mnist.ex_mnist_tensor_varpro_regression import build, images, normalize
from tnn.tensor_utils import dct_matrix

SIZES = (1000, 5000, 10000, 20000, 50000)
METHODS = (("joint", "Standard Adam"), ("full", "Full-batch VarPro"))


@torch.inference_mode()
def reconstruct(net, images_norm, prefix, method, size):
    summary = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    assert (summary["method"], summary["train_n"], summary["seed"], summary["test_n"]) == (
        method, size, 42, 10000
    )
    with prefix.with_suffix(".csv").open(newline="") as f:
        history = list(csv.DictReader(f))
    assert len(history) == 200
    selected = history[summary["best_epoch"]-1]
    assert float(selected["val_mse"]) == min(float(r["val_mse"]) for r in history)
    assert math.isclose(float(selected["val_mse"]), summary["validation_mse"])
    assert math.isclose(summary["validation_mse"], summary["rechecked_val_mse"])
    net.load_state_dict(torch.load(prefix.with_suffix(".best.pt"), weights_only=True,
                                    map_location="cpu"))
    net.eval()
    output = net(images_norm)
    assert torch.isfinite(output).all() and output.shape == (8, 1, 28, 28)
    print(f"{prefix.name}: best epoch {summary['best_epoch']}, "
          f"full test MSE {summary['test_mse']:.5f}")
    return (output * 0.3081 + 0.1307).clamp(0, 1), summary["test_mse"]


def plot_panel(rows, n, out):
    fig, axes = plt.subplots(3, 8, figsize=(11.2, 3.92))
    fig.subplots_adjust(left=.212, right=.994, bottom=.014, top=.875,
                        hspace=.036, wspace=.04)
    fig.suptitle(r"$n_{\mathrm{train}} = $ " + f"{n:,}", fontsize=17,
                 x=.603, y=.992)
    draw_rows(axes, rows)
    save(fig, out / f"reconstructions_n{n}")


def save(fig, stem):
    for ext in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(ext), dpi=200, facecolor="white")
    plt.close(fig)


def draw_rows(axes, rows):
    for axes_row, (label, digits) in zip(axes, rows):
        for ax, image in zip(axes_row, digits):
            ax.imshow(image.squeeze().numpy(), cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest", aspect="equal")
            ax.set_axis_off()
        axes_row[0].text(-.13, .5, label, transform=axes_row[0].transAxes,
                         va="center", ha="right", fontsize=14.5)


def plot_group(panels, number, out):
    height = 4.14
    fig = plt.figure(figsize=(11.2, height * len(panels)))
    for i, (n, rows) in enumerate(panels):
        top = 1.0 - i / len(panels)
        block = 1.0 / len(panels)
        grid = fig.add_gridspec(3, 8, left=.212, right=.994,
                                top=top - .13 * block, bottom=top - .95 * block,
                                hspace=.036, wspace=.04)
        axes = [[fig.add_subplot(grid[r, c]) for c in range(8)] for r in range(3)]
        fig.text(.603, top - .015 * block,
                 f"({chr(97+i)}) " + r"$N_{\mathrm{train}} = $ " + f"{n:,}",
                 va="top", ha="center", fontsize=17)
        draw_rows(axes, rows)
    save(fig, out / f"figure{number}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path,
                        default=ROOT / "examples/mnist/full_batch_varpro/results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    first_eight = images(args.data, train=False)[:8].clone()
    original = first_eight.float() / 255.
    normalized = normalize(first_eight)
    net = build(dct_matrix(28, dtype=torch.float32, device="cpu"))
    panels = []
    for n in SIZES:
        rows = [("Original", original)]
        for method, label in METHODS:
            prefix = args.results / f"{method}_{n}_42"
            prediction, score = reconstruct(net, normalized, prefix, method, n)
            rows.append((f"{label}\n(test MSE = {score:.5f})", prediction))
        plot_panel(rows, n, args.out)
        panels.append((n, rows))
    plot_group(panels[:3], 5, args.out)
    plot_group(panels[3:], 6, args.out)


if __name__ == "__main__":
    main()
