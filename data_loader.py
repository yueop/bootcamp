from pathlib import Path

import SimpleITK as sitk

patient_dir = Path(__file__).resolve().parent / "data/CAMUS_public/database_nifti/patient0001"
img = sitk.ReadImage(patient_dir / "patient0001_4CH_ED.nii.gz")
gt = sitk.ReadImage(patient_dir / "patient0001_4CH_ED_gt.nii.gz")
x = sitk.GetArrayFromImage(img)
y = sitk.GetArrayFromImage(gt)
lv = (y == 1)

print(x.shape, img.GetSpacing())

import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# 1. 원본 초음파 영상
axes[0].imshow(x, cmap='gray')
axes[0].set_title('Original Image')

# 2. Ground Truth 전체 마스크
axes[1].imshow(y, cmap='jet', vmin=0, vmax=3,
               interpolation='nearest')
axes[1].set_title('Ground Truth')

# 3. 원본 영상 + 좌심실 마스크
axes[2].imshow(x, cmap='gray')
axes[2].imshow(np.ma.masked_where(~lv, lv),
               cmap='Reds', alpha=0.5, vmin=0, vmax=1)
axes[2].set_title('LV Overlay')

for ax in axes:
    ax.axis('off')

plt.tight_layout()
plt.savefig('visualization.png', dpi=200, bbox_inches='tight')
plt.show()