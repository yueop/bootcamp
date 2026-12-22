import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import yaml
from pathlib import Path

cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="UTF-8"))

class Unet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = smp.Unet(cfg["encoder"], in_channels=1, classes=cfg["classes"])

    def forward(self,x):
        return self.net(x)

class DeepLabV3Plus(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = smp.DeepLabV3Plus(cfg["encoder"], in_channels=1, classes=cfg["classes"])
    
    def forward(self,x):
        return self.net(x)

ce = torch.nn.CrossEntropyLoss()                    
dice_loss = smp.losses.DiceLoss(mode="multiclass")          #영역 겹침 확인 픽셀마다 4개 클래스 중 1개만 정답         
m = m.cuda()
opt = torch.optim.Adam(m.parameters(), cfg["lr"])           #Adam은 가중치마다 학습 폭을 자동 조절하고 최근 기울기에 반영
