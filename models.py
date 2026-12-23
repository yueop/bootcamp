import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import yaml
from pathlib import Path

cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="UTF-8"))


ARCHS = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus,
         "fpn": smp.FPN, "linknet": smp.Linknet}


def build_model(*, pretrained=True, arch="unet", classes=None):
    classes = cfg["classes"] if classes is None else classes
    if classes not in (2, 4):
        raise ValueError("Expected 2 or 4 output classes")
    if arch in ("C0", "C1", "C2", "C3", "C4", "C5", "C7"):
        if classes != 4:
            raise ValueError("CAMUS C models require four classes")
        from repro.architectures import build
        return build(arch, pretrained)
    return ARCHS[arch](cfg["encoder"], encoder_weights=cfg.get("encoder_weights") if pretrained else None,
                    in_channels=1, classes=classes)


class Unet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = build_model()

    def forward(self, x):
        return self.net(x)


class DeepLabV3Plus(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = smp.DeepLabV3Plus(
            cfg["encoder"], encoder_weights=cfg.get("encoder_weights"),
            in_channels=1, classes=cfg["classes"],
        )

    def forward(self, x):
        return self.net(x)


ce = nn.CrossEntropyLoss()
dice_loss = smp.losses.DiceLoss(mode="multiclass")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    x = torch.randn(2, 1, 256, 256, device=device)
    print(model(x).shape)
