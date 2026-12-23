"""CAMUS validation preview. Run python visualize.py [--patient 401] [--show]."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.colors import to_rgba
import numpy as np
import torch

from datasets import CamusDataset
from models import build_model, cfg

ROOT = Path(__file__).resolve().parent
COLORS = ("#2dd4bf", "#ffb629", "#ff527b")


def plot_curves(rows, best):
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.subplots_adjust(top=.82, bottom=.09, left=.09, right=.97, hspace=.49, wspace=.27)
    fig.suptitle(f"CAMUS   /   Training history     |     Best validation loss at epoch {best}",
                 y=.97, fontsize=15, weight="bold")
    for ax, (key, title) in zip(axes.flat, [
        ("loss", "Loss (CE + Dice loss)"), ("accuracy", "Pixel accuracy"),
        ("dice", "LV Dice"), ("iou", "LV IoU")
    ]):
        for phase, label, color in [("train", "Train", "#2457bb"), ("val", "Validation", "#c35018")]:
            values = [float(row[f"{phase}_{key}"]) for row in rows]
            ax.plot(epochs, values, ".-", color=color, label=label, lw=2)
        ax.axvline(best, ls="--", color="#69778d", lw=1, label="Best checkpoint")
        ax.scatter(best, values[epochs.index(best)], color="#c35018", edgecolors="white", s=65, zorder=4)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        if key != "loss":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .93), ncol=3, frameon=False)
    return fig


@torch.inference_mode()
def plot_patient(dataset, patient, checkpoint):
    model = build_model(pretrained=False, arch=checkpoint.get("arch", "unet"), classes=checkpoint.get("classes", 2))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    keys = [(patient, view, phase) for view in ("2CH", "4CH") for phase in ("ED", "ES")]
    pairs = [dataset[dataset.samples.index(key)] for key in keys]
    images, masks = map(torch.stack, zip(*pairs))
    predictions = (model(images).argmax(1) == 1).numpy()
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.8), facecolor="#101826")
    fig.subplots_adjust(left=.065, right=.985, top=.84, bottom=.115, wspace=.055, hspace=.18)
    fig.suptitle(f"CAMUS   /   {patient}     |     Validation     |     Epoch {checkpoint['epoch']}",
                 color="white", fontsize=16, weight="bold", y=.97)
    for i, (_, view, phase) in enumerate(keys):
        row, col = i // 2, 2 * (i % 2)
        raw, overlay = axes[row, col:col+2]
        truth, pred = masks[i].bool().numpy(), predictions[i]
        overlap = truth & pred
        dice = (2 * overlap.sum() + 1e-6) / (truth.sum() + pred.sum() + 1e-6)
        print(f"{patient} {view} {phase} Dice {dice:.4f}")
        for ax in (raw, overlay):
            ax.imshow(images[i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_axis_off()
        if col == 0:
            raw.text(-.11, .5, view, transform=raw.transAxes, color="white",
                     rotation=90, ha="center", va="center", fontsize=15, weight="bold")
        raw.set_title(f"{phase}   /   Original", color="white")
        overlay.set_title(f"{phase}   /   Dice {dice:.3f}", color="white")
        rgba = np.zeros((*truth.shape, 4))
        for region, color in zip((overlap, pred & ~truth, truth & ~pred), COLORS):
            rgba[region] = to_rgba(color, .5)
        overlay.imshow(rgba, interpolation="nearest")
    labels = ["LV overlap (TP)", "Extra prediction (FP)", "Missed LV (FN)"]
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, labels)],
               loc="lower center", bbox_to_anchor=(.5, .025), ncol=3,
               frameon=False, labelcolor="white", fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Run directory, defaults to latest with best.pth and history.csv")
    parser.add_argument("--patient", type=int, help="Validation patient number, defaults to first")
    parser.add_argument("--data", type=Path, default=ROOT / cfg["root"])
    parser.add_argument("--show", action="store_true", help="Also open interactive plot windows")
    args = parser.parse_args()
    if not args.show:
        plt.switch_backend("Agg")
    run = args.run or max((p.parent for p in (ROOT / "runs").glob("*/best.pth")
                           if p.with_name("history.csv").is_file()), default=None)
    if not run:
        parser.error("No training run found. Specify --run runs/RUN_ID")
    print(run)
    ckpt = torch.load(run / "best.pth", map_location="cpu", weights_only=True, mmap=True)
    if ckpt.get("split") not in ("team", "official"):
        parser.error("Missing split metadata. Choose a checkpoint with a known validation split.")
    dataset = CamusDataset(args.data, "validation", partition=ckpt["split"], clahe=ckpt.get("clahe", False),
                           image_size=ckpt.get("image_size", 256), mask_mode=ckpt.get("mask_mode", "nearest"))
    patient = dataset.patients[0] if args.patient is None else f"patient{args.patient:04d}"
    if patient not in dataset.patients:
        parser.error(f"{patient} is outside the {ckpt['split']} validation set.")
    with (run / "history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    plots = {"curves": plot_curves(rows, ckpt["epoch"]),
             f"{patient}_segmentation": plot_patient(dataset, patient, ckpt)}
    for name, fig in plots.items():
        path = run / f"{name}.png"
        fig.savefig(path, dpi=160)
        print(path)
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
