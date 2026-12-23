import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from models import build_model, cfg

ROOT = Path(__file__).resolve().parent


def training_loaders(root, split, batch_size):
    if split == "official" or root is not None:
        from datasets import make_loaders
        return make_loaders(root if root is not None else ROOT / cfg["root"],
                            batch_size or cfg["batch_size"], partition=split)

    from data import train_loader, val_loader
    if batch_size is None or batch_size == train_loader.batch_size:
        return train_loader, val_loader

    from torch.utils.data import DataLoader
    return (DataLoader(train_loader.dataset, batch_size=batch_size, shuffle=True),
            DataLoader(val_loader.dataset, batch_size=batch_size, shuffle=False))


def segmentation_loss(logits, target):
    if logits.size(1) == 4:
        probs = logits.softmax(1)[:, 1:]
        truth = (target[:, None] == torch.arange(1, 4, device=target.device)[None, :, None, None])
        intersection = (probs * truth).sum((2, 3))
        total = probs.sum((2, 3)) + truth.sum((2, 3))
        return F.cross_entropy(logits, target) + 1 - ((2*intersection+1e-6)/(total+1e-6)).mean()
    # Cross-entropy takes raw logits. Soft Dice uses LV probabilities.
    probability = logits.softmax(dim=1)[:, 1]
    intersection = (probability * target).sum(dim=(1, 2))
    total = probability.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = (2 * intersection + 1e-6) / (total + 1e-6)
    return F.cross_entropy(logits, target) + (1 - dice.mean())


@torch.no_grad()
def batch_scores(logits, target):
    if logits.size(1) == 4:
        pred = logits.argmax(1)
        ids = torch.arange(1, 4, device=target.device)[None, :, None, None]
        a, b = pred[:, None] == ids, target[:, None] == ids
        inter = (a & b).sum((2, 3))
        union = (a | b).sum((2, 3))
        dice = (2*inter+1e-6)/(union+inter+1e-6)
        iou = (inter+1e-6)/(union+1e-6)
        return dice.mean(1).sum(), iou.mean(1).sum(), (pred == target).float().mean((1,2)).sum()
    prediction = logits.argmax(dim=1) == 1
    truth = target == 1
    intersection = (prediction & truth).sum(dim=(1, 2))
    union = (prediction | truth).sum(dim=(1, 2))
    dice = (2 * intersection + 1e-6) / (union + intersection + 1e-6)
    iou = (intersection + 1e-6) / (union + 1e-6)
    accuracy = (prediction == truth).float().mean(dim=(1, 2))
    return dice.sum(), iou.sum(), accuracy.sum()


def run_epoch(model, loader, device, optimizer=None, *, phase=None, loss_fn=segmentation_loss):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(4, device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for images, masks in tqdm(loader, desc=phase or ("train" if training else "val"), leave=False):
            images = images.to(device)
            if masks.ndim == 4:
                masks = masks.squeeze(1)
            masks = masks.to(device, dtype=torch.long)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, masks)
            if training:
                loss.backward()
                optimizer.step()

            # Sum per-image scores so the final partial batch has the right weight.
            scores = batch_scores(logits[0] if isinstance(logits, tuple) else logits, masks)
            count += images.size(0)
            totals += torch.stack((loss.detach() * images.size(0), *scores))

    if count == 0:
        raise ValueError("Empty data loader")
    if not torch.isfinite(totals).all():
        raise FloatingPointError("Non-finite loss or metric")
    return dict(zip(("loss", "dice", "iou", "accuracy"), (totals / count).tolist()))


def fit(model, train_loader, val_loader, device, output, epochs=30, patience=7, lr=1e-3, *, split=None,
        arch="unet", optimizer_name="adam", weight_decay=0., train_loss_fn=segmentation_loss):
    output.mkdir(parents=True, exist_ok=False)
    model.to(device)
    optimizer_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[optimizer_name]
    optimizer = optimizer_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    best_loss = float("inf")
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        train = run_epoch(model, train_loader, device, optimizer, loss_fn=train_loss_fn)
        val = run_epoch(model, val_loader, device)
        scheduler.step(val["loss"])
        for phase, metrics in (("train", train), ("val", val)):
            row.update({f"{phase}_{key}": value for key, value in metrics.items()})
        history.append(row)
        with (output / "history.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        print(f"Epoch {epoch}/{epochs}  train loss {train['loss']:.4f}  "
              f"val loss {val['loss']:.4f}  val Dice {val['dice']:.4f}  "
              f"val IoU {val['iou']:.4f}  val accuracy {val['accuracy']:.4f}", flush=True)

        improved = val["loss"] < best_loss
        if improved:
            best_loss = val["loss"]
            stale_epochs = 0
        else:
            stale_epochs += 1

        checkpoint = {
            "image_size": getattr(train_loader.dataset, "size", (256,256))[0],
            "mask_mode": getattr(train_loader.dataset, "mask_mode", "nearest"),
            "seed": getattr(train_loader.dataset, "seed", None),
            "experiment": getattr(train_loader.dataset, "experiment", None),
            "classes": getattr(train_loader.dataset, "classes", 2),
            "clahe": getattr(train_loader.dataset, "clahe", False),
            "skip_poor_blur": getattr(train_loader.dataset, "skip_poor_blur", False),
            "arch": arch, "optimizer_name": optimizer_name, "weight_decay": weight_decay,
            "split": split or getattr(train_loader.dataset, "partition", None),
            "augment": getattr(train_loader.dataset, "augment", None),
            **row, "best_loss": best_loss, "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        }
        for name in (["checkpoint", "best"] if improved else ["checkpoint"]):
            temporary = output / f"{name}.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output / f"{name}.pth")
        if stale_epochs >= patience:
            print(f"Early stopping after {stale_epochs} epochs without improvement")
            break
    return history


if __name__ == "__main__":
    from datetime import datetime

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="Override data.py with a custom CAMUS root")
    parser.add_argument("--split", choices=["official", "team"], default="team",
                        help="CAMUS split files or patient number order from data.py")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=cfg["epochs"])
    parser.add_argument("--batch-size", type=int, help="Override loader batch size")
    parser.add_argument("--lr", type=float, default=cfg["lr"])
    parser.add_argument("--patience", type=int, default=cfg["epochs"])
    args = parser.parse_args()
    if min(args.epochs, args.lr, args.patience) <= 0 or (args.batch_size is not None and args.batch_size <= 0):
        parser.error("epochs, batch size, learning rate and patience must be positive")

    output = args.output or ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = training_loaders(args.data, args.split, args.batch_size)
    print(f"{device}  split {args.split}  batch {train_loader.batch_size}  {output}")
    print(f"Frames: train {len(train_loader.dataset)}  val {len(val_loader.dataset)}")
    model = build_model()
    fit(model, train_loader, val_loader, device, output, args.epochs, args.patience, args.lr, split=args.split)
