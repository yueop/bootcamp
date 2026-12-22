import SimpleITK as sitk
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import random
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset, DataLoader

#리스트 생성성
img_train = list()
gt_train = list()
x_train = list()
y_train = list()

img_val = list()
gt_val = list()
x_val = list()
y_val = list()

img_test = list()
gt_test = list()
x_test = list()
y_test = list()

#데이터셋 분류
for i in range(1, 501):
    #print(str(i))
    img_name = "database_nifti/patient{:04d}/patient{:04d}_4CH_ED.nii.gz".format(i, i)
    gt_name = "database_nifti/patient{:04d}/patient{:04d}_4CH_ED_gt.nii.gz".format(i, i)

    #train data
    if(i <= 400):
        img_train.append(sitk.ReadImage(img_name))
        gt_train.append(sitk.ReadImage(gt_name))

        x_train.append(sitk.GetArrayFromImage(img_train[-1]))
        y_train.append(sitk.GetArrayFromImage(gt_train[-1]))

    #val data
    elif(i <= 450 and i > 400):
        img_val.append(sitk.ReadImage(img_name))
        gt_val.append(sitk.ReadImage(gt_name))

        x_val.append(sitk.GetArrayFromImage(img_val[-1]))
        y_val.append(sitk.GetArrayFromImage(gt_val[-1]))
    
    #test data
    elif(i > 450):
        img_test.append(sitk.ReadImage(img_name))
        gt_test.append(sitk.ReadImage(gt_name))

        x_test.append(sitk.GetArrayFromImage(img_test[-1]))
        y_test.append(sitk.GetArrayFromImage(gt_test[-1]))
#출력 중간 확인인
#print(x[105].shape, img[105].GetSpacing())

#훈련용 데이터 리사이즈 리스트 생성
x_t_256 = list()
y_t_256 = list()

#사이즈
SIZE = 256

#훈련용 데이터 리사이즈
for i in range(400):

    # (1, H, W) -> (H, W)
    a = np.squeeze(x_train[i]).astype(np.float32)
    m = np.squeeze(y_train[i]).astype(np.float32)   # 보간 함수는 float 입력이 필요

    # (H, W) -> (1, 1, H, W): (배치, 채널, 높이, 너비)
    a = torch.from_numpy(a)[None, None]
    m = torch.from_numpy(m)[None, None]

    # 영상: 부드러운 보간
    a = F.interpolate(a, size=(SIZE, SIZE), mode="bilinear",
                      align_corners=False, antialias=True)
    

    # 마스크: nearest, 라벨 값(0·1·2·3)이 섞이지 않음
    m = F.interpolate(m, size=(SIZE, SIZE), mode="nearest")

    #라벨1만 저장장
    m = (m==1).float()

    #min-max 정규화
    a = (a-a.min()) / (a.max() - a.min() + 1e-8)

    x_t_256.append(a[0])            # (1, 256, 256)
    y_t_256.append(m[0].long())     # (1, 256, 256), 정수 라벨

X_train = torch.stack(x_t_256)            # (500, 1, 256, 256)
Y_train = torch.stack(y_t_256)            # (500, 1, 256, 256)

#밸리데이션 데이터 리사이즈 리스트 생성성
x_v_256 = list()
y_v_256 = list()

#밸리데이션 데이터 리사이즈
for i in range(50):
    
    # (1, H, W) -> (H, W)
    a = np.squeeze(x_val[i]).astype(np.float32)
    m = np.squeeze(y_val[i]).astype(np.float32)   # 보간 함수는 float 입력이 필요

    # (H, W) -> (1, 1, H, W): (배치, 채널, 높이, 너비)
    a = torch.from_numpy(a)[None, None]
    m = torch.from_numpy(m)[None, None]

    # 영상: 부드러운 보간
    a = F.interpolate(a, size=(SIZE, SIZE), mode="bilinear",
                      align_corners=False, antialias=True)

    # 마스크: nearest, 라벨 값(0·1·2·3)이 섞이지 않음
    m = F.interpolate(m, size=(SIZE, SIZE), mode="nearest")

    #라벨1만 저장장
    m = (m==1).float()

    #min-max 정규화
    a = (a-a.min()) / (a.max() - a.min() + 1e-8)

    x_v_256.append(a[0])            # (1, 256, 256)
    y_v_256.append(m[0].long())     # (1, 256, 256), 정수 라벨

X_val = torch.stack(x_v_256)            # (500, 1, 256, 256)
Y_val = torch.stack(y_v_256)            # (500, 1, 256, 256)

#테스트용 데이터 리사이즈 리스트 생성
x_test_256 = list()
y_test_256 = list()

#테스트용 데이터 리사이즈
for i in range(50):
    
    # (1, H, W) -> (H, W)
    a = np.squeeze(x_test[i]).astype(np.float32)
    m = np.squeeze(y_test[i]).astype(np.float32)   # 보간 함수는 float 입력이 필요

    # (H, W) -> (1, 1, H, W): (배치, 채널, 높이, 너비)
    a = torch.from_numpy(a)[None, None]
    m = torch.from_numpy(m)[None, None]

    # 영상: 부드러운 보간
    a = F.interpolate(a, size=(SIZE, SIZE), mode="bilinear",
                      align_corners=False, antialias=True)

    # 마스크: nearest, 라벨 값(0·1·2·3)이 섞이지 않음
    m = F.interpolate(m, size=(SIZE, SIZE), mode="nearest")

    #라벨1만 저장장
    m = (m==1).float()
    
    #min-max 정규화
    a = (a-a.min()) / (a.max() - a.min() + 1e-8)

    x_test_256.append(a[0])            # (1, 256, 256)
    y_test_256.append(m[0].long())     # (1, 256, 256), 정수 라벨

X_test = torch.stack(x_test_256)            # (500, 1, 256, 256)
Y_test = torch.stack(y_test_256)            # (500, 1, 256, 256)

#출력 중간 확인
"""
print(X_train.shape, Y_train.shape)
print(X_train.dtype, Y_train.dtype)
print(torch.unique(Y_train))

print(X_val.shape, Y_val.shape)
print(X_val.dtype, Y_val.dtype)
print(torch.unique(Y_val))

print(X_test.shape, Y_test.shape)
print(X_test.dtype, Y_test.dtype)
print(torch.unique(Y_test))
"""

#배치 사이즈 4 설정
#train_DataLoader
train_dataset = TensorDataset(X_train, Y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)
"""
for images, masks in train_loader:
    print(images.shape)
    print(masks.shape)
    break
    """

#val_DataLoader
val_dataset = TensorDataset(X_val, Y_val)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=True
)

"""
for images, masks in val_loader:
    print(images.shape)
    print(masks.shape)
    break
"""
    
#test_DataLoader
test_dataset = TensorDataset(X_test, Y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=True
)
"""
for images, masks in test_loader:
    print(images.shape)
    print(masks.shape)
    break
"""

#영상 밝기 정규화 확인
#print(X_train.min().item(), X_train.max().item())
#print(X_val.min().item(), X_val.max().item())
#print(X_test.min().item(), X_test.max().item())

ang = 15            #각도
blur = 0.5          #블러정도
bright = 0.2        #밝기
contrast = 0.2      #대비
rotate_per = 0.5    #각도 적용 확률
blur_per = 0.3      #블러 적용 확률
bright_per = 0.5    #밝기 적용 확률
contrast_per = 0.5  #대비 적용 확률률


class CamusDataset(Dataset):
    def __init__(self, X, Y, augment=False):
        self.X = X                  # (N, 1, 256, 256), 0~1 float
        self.Y = Y                  # (N, 1, 256, 256), 0.0/1.0 float
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]             # (1, 256, 256)
        y = self.Y[idx]

        if self.augment:
            # 1. 회전: 영상과 마스크에 같은 각도 적용
            if random.random() < rotate_per:
                angle = random.uniform(ang * -1, ang)
                x = TF.rotate(x, angle, interpolation=InterpolationMode.BILINEAR)
                y = TF.rotate(y, angle, interpolation=InterpolationMode.NEAREST)

            # 2. 블러: 영상만
            if random.random() < blur_per:
                sigma = random.uniform(1.0-blur, 1.0+blur)
                x = TF.gaussian_blur(x, kernel_size=5, sigma=sigma)

            # 3. 밝기: 영상만
            if random.random() < bright_per:
                x = TF.adjust_brightness(x, random.uniform(1.0-bright, 1.0+bright))

            # 4. 대비: 영상만
            if random.random() < contrast_per:
                x = TF.adjust_contrast(x, random.uniform(1.0-contrast, 1.0+contrast))

            x = x.clamp(0.0, 1.0)   # 밝기/대비 후 0~1 범위 유지

        return x, y


# train만 augment=True, val/test는 원본 그대로
train_ds = CamusDataset(X_train, Y_train, augment=True)
val_ds   = CamusDataset(X_val,   Y_val,   augment=False)
test_ds  = CamusDataset(X_test,  Y_test,  augment=False)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False)
