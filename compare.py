"""Member-isolated CAMUS architecture experiments in WSL."""
import argparse
import csv
import fcntl
import gc
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from datasets import CamusDataset, augment_pair
from models import ARCHS, build_model, cfg
from train import ROOT, fit


class CachedFrames(Dataset):
    def __init__(self, split, augment, args):
        source = CamusDataset(ROOT / cfg["root"], split, partition=args.split, clahe=args.clahe, classes=args.classes)
        self.classes = args.classes
        self.clahe = args.clahe
        self.skip_poor_blur = args.skip_poor_blur and augment
        self.poor = []
        for patient, view, _ in source.samples:
            path = source.directory / patient / f"Info_{view}.cfg"
            quality = next(s.split()[-1] for s in path.read_text().splitlines()
                           if s.startswith("ImageQuality:"))
            assert quality in {"Poor", "Medium", "Good"}
            self.poor.append(quality == "Poor")
        print(split, "poor frames", sum(self.poor), flush=True)
        self.frames = [(x, y.byte()) for x, y in source]
        self.augment = augment

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        x, y = self.frames[i]
        y = y.long()
        if self.augment:
            x, y = augment_pair(x, y.unsqueeze(0), skip_blur=self.skip_poor_blur and self.poor[i])
            y = y.squeeze(0)
        return x, y


def experiment(args, name, train, val, device, folder):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build_model(arch=name, classes=args.classes)
    gen = torch.Generator().manual_seed(args.seed)
    loaders = (DataLoader(train, args.batch_size, shuffle=True, generator=gen),
               DataLoader(val, args.batch_size))
    print(name, device, len(train), len(val), flush=True)
    start = time.monotonic()
    rows = fit(model, *loaders, device, folder / name, args.epochs, args.patience,
               args.lr, split=args.split, arch=name, optimizer_name=args.optimizer,
               weight_decay=args.weight_decay)
    best = min(rows, key=lambda row: row["val_loss"])
    return dict(model=name, epochs=len(rows), seconds=round(time.monotonic()-start, 2),
                peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20)
                if device.type == "cuda" else 0,
                parameters=sum(p.numel() for p in model.parameters()), **best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", required=True)
    parser.add_argument("--split", choices=["team", "official"], default="team")
    parser.add_argument("--classes", type=int, choices=[2,4], default=2)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--skip-poor-blur", action="store_true")
    parser.add_argument("--models", nargs="+", choices=list(ARCHS), default=list(ARCHS))
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--parallel", action="store_true", help="Share GPU with other parallel jobs")
    args = parser.parse_args()
    if not args.member.replace("-", "").replace("_", "").isalnum():
        parser.error("Use letters, digits, - or _ for member")
    if len(args.models) != len(set(args.models)):
        parser.error("Duplicate model names")
    if min(args.epochs, args.patience, args.lr) <= 0 or args.batch_size < 2 or args.weight_decay < 0:
        parser.error("Check training parameters")
    torch.set_num_threads(2)
    folder = ROOT / "runs" / args.member / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    with (ROOT / "runs" / ".compare.lock").open("a") as lock:
        print("Waiting for GPU lock...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_SH if args.parallel else fcntl.LOCK_EX)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        settings = dict(vars(args), device=str(device), encoder=cfg["encoder"],
                        weights=cfg["encoder_weights"], loss="CE+Dice")
        (folder / "settings.json").write_text(json.dumps(settings, indent=2))
        print("Loading training and validation frames", flush=True)
        train = CachedFrames("training", not args.no_augment, args)
        val = CachedFrames("validation", False, args)
        for i, name in enumerate(args.models):
            result = experiment(args, name, train, val, device, folder)
            with (folder / "summary.csv").open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=result.keys())
                if not i:
                    writer.writeheader()
                writer.writerow(result)
            print(result, flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
