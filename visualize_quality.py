from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import SimpleITK as sitk

root = Path(__file__).resolve().parent
database = root / "data/CAMUS_public/database_nifti"
qualities = ("Good", "Medium", "Poor")
samples = {}

# Select the first patient ID for each 4CH quality grade.
for config in sorted(database.glob("patient*/Info_4CH.cfg")):
    for line in config.read_text().splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "ImageQuality":
            samples.setdefault(value.strip(), config.parent)
            break
    if all(grade in samples for grade in qualities):
        break

colors = ["black", "#ff535c", "#41c7de", "#ffca55"]
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
fig.subplots_adjust(left=0.125, right=0.985, top=0.89, bottom=0.085,
                    wspace=0.045, hspace=0.08)
fig.suptitle("CAMUS image quality   |   4CH at end-diastole", fontsize=18, y=0.98)

for row, grade in enumerate(qualities):
    folder = samples[grade]
    stem = folder.name + "_4CH_ED"
    image = sitk.GetArrayFromImage(sitk.ReadImage(folder / (stem + ".nii.gz")))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(folder / (stem + "_gt.nii.gz")))
    assert image.shape == mask.shape and np.isin(mask, [0, 1, 2, 3]).all()
    print(grade, folder.name, image.shape, image.min(), image.max(), np.unique(mask))
    original, labels, overlay = axes[row]
    for ax in (original, overlay):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    labels.imshow(mask, cmap=ListedColormap(colors), vmin=0, vmax=3, interpolation="nearest")
    overlay.imshow(np.ma.masked_where(mask != 1, mask), cmap=ListedColormap(colors[1:2]),
                   alpha=0.5, interpolation="nearest")
    original.text(-0.06, 0.54, grade, transform=original.transAxes, ha="right",
                  fontsize=14, weight="bold")
    original.text(-0.06, 0.43, folder.name, transform=original.transAxes, ha="right",
                  fontsize=10, color="#465469")
    for ax in axes[row]:
        ax.axis("off")

for ax, title in zip(axes[0], ["Original", "Ground truth", "LV overlay (50%)"]):
    ax.set_title(title, fontsize=14, pad=9)
names = ["LV cavity", "Myocardium", "Left atrium"]
fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(colors[1:], names)],
           loc="lower center", ncol=3, frameon=False, fontsize=12, borderaxespad=1)
fig.savefig(root / "quality_comparison.png", dpi=180)
plt.close(fig)

