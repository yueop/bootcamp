import SimpleITK as sitk
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

#리스트 생성성
img_train = list()
gt_train = list()
x_train = list()
y_train = list()
lv_train = list()

img_val = list()
gt_val = list()
x_val = list()
y_val = list()
lv_val = list()

img_test = list()
gt_test = list()
x_test = list()
y_test = list()
lv_test = list()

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

        lv_trian = (y_train==1)

    #val data
    elif(i <= 450 and i > 400):
        img_val.append(sitk.ReadImage(img_name))
        gt_val.append(sitk.ReadImage(gt_name))

        x_val.append(sitk.GetArrayFromImage(img_val[-1]))
        y_val.append(sitk.GetArrayFromImage(gt_val[-1]))
        lv_val = (y_val==1)
    
    #test data
    elif(i > 450):
        img_test.append(sitk.ReadImage(img_name))
        gt_test.append(sitk.ReadImage(gt_name))

        x_test.append(sitk.GetArrayFromImage(img_test[-1]))
        y_test.append(sitk.GetArrayFromImage(gt_test[-1]))
        lv_test = (y_test==1)

#print(x[105].shape, img[105].GetSpacing())

x_t_256 = list()
y_t_256 = list()

SIZE = 256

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

    #min-max 정규화
    a = (a-a.min()) / (a.max() - a.min() + 1e-8)

    x_t_256.append(a[0])            # (1, 256, 256)
    y_t_256.append(m[0].long())     # (1, 256, 256), 정수 라벨

X_train = torch.stack(x_t_256)            # (500, 1, 256, 256)
Y_train = torch.stack(y_t_256)            # (500, 1, 256, 256)

x_v_256 = list()
y_v_256 = list()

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

    #min-max 정규화
    a = (a-a.min()) / (a.max() - a.min() + 1e-8)

    x_v_256.append(a[0])            # (1, 256, 256)
    y_v_256.append(m[0].long())     # (1, 256, 256), 정수 라벨

X_val = torch.stack(x_v_256)            # (500, 1, 256, 256)
Y_val = torch.stack(y_v_256)            # (500, 1, 256, 256)

x_test_256 = list()
y_test_256 = list()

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

    #min-max 정규화
    a = (a-a.min()) / (a.max() - a.min() + 1e-8)

    x_test_256.append(a[0])            # (1, 256, 256)
    y_test_256.append(m[0].long())     # (1, 256, 256), 정수 라벨

X_test = torch.stack(x_test_256)            # (500, 1, 256, 256)
Y_test = torch.stack(y_test_256)            # (500, 1, 256, 256)

#출력 중간 확인인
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

#영상 밝기 확인
#print(X_train.min().item(), X_train.max().item())
#print(X_val.min().item(), X_val.max().item())
#print(X_test.min().item(), X_test.max().item())