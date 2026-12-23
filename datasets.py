import random
from pathlib import Path

import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


ang = 15            #각도
blur = 0.5          #블러정도
bright = 0.2        #밝기
contrast = 0.2      #대비
rotate_per = 0.5    #각도 적용 확률
blur_per = 0.3      #블러 적용 확률
bright_per = 0.5    #밝기 적용 확률
contrast_per = 0.5  #대비 적용 확률률


def augment_pair(x, y, blur_ok=True):
    # 1. 회전: 영상과 마스크에 같은 각도 적용
    if random.random() < rotate_per:
        angle = random.uniform(ang * -1, ang)
        x = TF.rotate(x, angle, interpolation=InterpolationMode.BILINEAR)
        y = TF.rotate(y, angle, interpolation=InterpolationMode.NEAREST)
    # 2. 블러: 영상만 / 화질 나쁨인경우 제외
    if blur_ok and random.random() < blur_per:
        sigma = random.uniform(1.0 - blur, 1.0 + blur)
        x = TF.gaussian_blur(x, kernel_size=5, sigma=sigma)
    # 3. 밝기: 영상만
    if random.random() < bright_per:
        x = TF.adjust_brightness(x, random.uniform(1.0 - bright, 1.0 + bright))
    # 4. 대비: 영상만
    if random.random() < contrast_per:
        x = TF.adjust_contrast(x, random.uniform(1.0 - contrast, 1.0 + contrast))
    x = x.clamp(0.0, 1.0)   # 밝기/대비 후 0~1 범위 유지
    return x, y


class CamusDataset(Dataset):
    """One 4CH end-diastolic frame per patient, with LV as class 1."""

    def __init__(self, root, split, *, partition="official", augment=False):
        root = Path(root)
        self.partition = partition
        if partition == "team":
            ranges = {"training": (1, 401), "validation": (401, 451), "testing": (451, 501)}
            self.patients = [f"patient{i:04d}" for i in range(*ranges[split])]
        elif partition == "official":
            split_file = root / "database_split" / f"subgroup_{split}.txt"
            self.patients = split_file.read_text().split()
        else:
            raise ValueError(f"Unknown partition: {partition}")
        self.augment = augment and split == "training"
        self.directory = root / "database_nifti"

        self.samples = [(patient, view, phase) for patient in self.patients for view in ["2CH", "4CH"] for phase in ["ED", "ES"]]

        # 화질은 (환자, 단면)별로 다르다. 증강할 때만 필요하므로 학습용에서만 읽는다.
        self.quality = {}
        if self.augment:
            for patient in self.patients:
                for view in ["2CH", "4CH"]:
                    self.quality[(patient, view)] = read_quality(
                        self.directory / patient / f"Info_{view}.cfg")



    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        patient, view, phase = self.samples[index]
        prefix = self.directory / patient / f"{patient}_{view}_{phase}"
        image = self.read_frame(f"{prefix}.nii.gz")
        mask = self.read_frame(f"{prefix}_gt.nii.gz")
        if image.shape != mask.shape:
            raise ValueError(f"Image and label sizes differ for {patient}")

        image = F.interpolate(image, size=(256, 256), mode="bilinear",
                              align_corners=False, antialias=True)
        image = (image - image.min()) / (image.max() - image.min()).clamp_min(1e-8)
        mask = F.interpolate(mask, size=(256, 256), mode="nearest")
        image = image[0]
        mask = (mask[0] == 1).long()
        if self.augment:
            blur_ok = (self.quality.get((patient, view)) or "").lower() != "poor"
            image, mask = augment_pair(image, mask, blur_ok=blur_ok)
        return image, mask[0]

    @staticmethod
    def read_frame(path):
        frame = sitk.GetArrayFromImage(sitk.ReadImage(path)).squeeze()
        if frame.ndim != 2:
            raise ValueError(f"Expected a single 2D frame in {path}")
        return torch.from_numpy(frame).float()[None, None]

#화질 읽어오기
def read_quality(cfg_path):
    """Info_*.cfg에서 ImageQuality(Good/Medium/Poor)를 읽는다. 없으면 None."""
    try:
        for line in Path(cfg_path).read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "ImageQuality":
                return value.strip()
    except FileNotFoundError:
        pass
    return None

def make_loaders(root, batch_size=8, *, partition="official", augment=True):
    train = CamusDataset(root, "training", partition=partition, augment=augment)
    val = CamusDataset(root, "validation", partition=partition)
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(val, batch_size=batch_size, shuffle=False))
