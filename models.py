import segmentation_models_pytorch as smp
import torch
import yaml
from pathlib import Path

cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="UTF-8"))


def build_model(*, pretrained=True):
    if cfg["classes"] != 2:
        raise ValueError("LV segmentation requires two classes: background and LV")
    return smp.Unet(cfg["encoder"], encoder_weights=cfg.get("encoder_weights") if pretrained else None,
                    in_channels=1, classes=cfg["classes"])


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    x = torch.randn(2, 1, 256, 256, device=device)
    print(model(x).shape)
