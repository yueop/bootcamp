"""Export LV predictions for one validation patient, without reading GT."""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from datasets import CamusDataset, apply_clahe
from models import build_model, cfg

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", type=int, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing best.pth")
    parser.add_argument("--data", type=Path, default=ROOT / cfg["root"])
    args = parser.parse_args()
    checkpoint = torch.load(args.run / "best.pth", map_location="cpu", weights_only=True, mmap=True)
    dataset = CamusDataset(args.data, "validation", partition=checkpoint["split"])
    patient = f"patient{args.patient:04d}"
    if patient not in dataset.patients:
        parser.error(f"{patient} is outside the checkpoint validation split")
    model = build_model(pretrained=False, arch=checkpoint.get("arch", "unet"), classes=checkpoint.get("classes", 2))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    result = dict(patient=patient, epoch=checkpoint["epoch"], run=args.run.name)
    for view in ("2CH", "4CH"):
        for phase in ("ED", "ES"):
            key = f"{view}_{phase}"
            path = dataset.directory / patient / f"{patient}_{key}.nii.gz"
            source = sitk.ReadImage(str(path))
            if source.GetDimension() > 2 and any(n != 1 for n in source.GetSize()[2:]):
                raise ValueError(f"Expected a single frame in {path}")
            width, height = source.GetSize()[:2]
            # Match the image preprocessing in datasets.py, without loading labels.
            image = torch.from_numpy(sitk.GetArrayFromImage(source)).float().reshape(1, 1, height, width)
            image = F.interpolate(image, (checkpoint.get("image_size", 256),) * 2, mode="bilinear", align_corners=False, antialias=True)
            image = (image - image.min()) / (image.max() - image.min()).clamp_min(1e-8)
            if checkpoint.get("clahe", False):
                image = apply_clahe(image[0])[None]
            mask = (model(image).argmax(1, keepdim=True) == 1).float()
            # Restore the original grid before attaching the original pixel spacing.
            native = F.interpolate(mask, (height, width), mode="nearest-exact")[0, 0]
            result[key] = native.byte().numpy()
            result[key + "_spacing_xy_mm"] = np.array(source.GetSpacing()[:2])
            print(key, native.shape, "LV pixels", int(native.sum()))
    folder = args.run / "lv_masks"
    folder.mkdir(exist_ok=True)
    output = folder / f"{patient}.npz"
    np.savez_compressed(output, **result)
    print(output)


if __name__ == "__main__":
    main()
