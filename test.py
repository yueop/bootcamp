"""Evaluate a saved CAMUS checkpoint on its held-out patients."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets import CamusDataset
from models import build_model, cfg
from train import ROOT, run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / cfg["root"])
    parser.add_argument("--split", choices=["official", "team"],
                        help="Required for older checkpoints without split metadata")
    parser.add_argument("--batch-size", type=int, default=cfg["batch_size"])
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved_split = checkpoint.get("split")
    if saved_split and args.split and saved_split != args.split:
        parser.error("The requested split conflicts with the training checkpoint")
    split = saved_split or args.split
    if not split:
        parser.error("Specify --split team or --split official for this older checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False, arch=checkpoint.get("arch", "unet"), classes=checkpoint.get("classes", 2))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    dataset = CamusDataset(args.data, "testing", partition=split, clahe=checkpoint.get("clahe", False),
                           classes=checkpoint.get("classes", 2), image_size=checkpoint.get("image_size", 256),
                           mask_mode=checkpoint.get("mask_mode", "nearest"))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    scores = run_epoch(model, loader, device, phase="test")
    print(f"Test split={split} patients={len(dataset.patients)} frames={len(dataset)} epoch={checkpoint['epoch']}")
    for name, value in scores.items():
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()
