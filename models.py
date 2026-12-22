import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import yaml
from pathlib import Path

cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="UTF-8"))

if __name__ == "__main__":
    m = smp.Unet(cfg["encoder"], in_channels=1, classes=cfg["classes"])
    #ce = torch.nn.CrossEntropyLoss()
    dice_loss = smp.losses.DiceLoss(mode="multiclass")
    m = m.cuda()
    opt = torch.optim.Adam(m.parameters(), cfg["lr"])
    x = torch.randn(2,1,256,256).cuda()
    print(m(x).shape)