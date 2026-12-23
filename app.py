"""LV Segmentation Demo (Streamlit)

저장소 루트(train.py, models.py가 있는 폴더)에 두고 실행:
    streamlit run app.py

필요 조건
- runs/<실행폴더>/best.pth  (train.py가 만든 체크포인트)
- data/CAMUS_public/database_nifti  (config.yaml의 root)
"""
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import streamlit as st
import torch
import torch.nn.functional as F

from models import build_model, cfg

ROOT = Path(__file__).resolve().parent
DATA = ROOT / cfg["root"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZE = 256  # datasets.py와 같은 입력 크기

GT_COLOR = (40, 220, 90)     # 정답(GT): 초록
PRED_COLOR = (255, 70, 70)   # 예측: 빨강

st.set_page_config(page_title="LV Segmentation Demo", layout="wide")


# ───────────────────────── 데이터 / 모델 ─────────────────────────
def patient_list(split, name):
    """datasets.py와 같은 규칙으로 분할별 환자 목록을 만든다."""
    if split == "team":
        ranges = {"training": (1, 401), "validation": (401, 451), "testing": (451, 501)}
        return [f"patient{i:04d}" for i in range(*ranges[name])]
    return (DATA / "database_split" / f"subgroup_{name}.txt").read_text().split()


@st.cache_resource(show_spinner="모델 불러오는 중...")
def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    meta = {"epoch": ckpt.get("epoch"), "split": ckpt.get("split") or "official"}
    return model, meta


def read_nifti(path):
    """2D 프레임 배열(H, W)과 픽셀 간격(sx, sy, mm)을 돌려준다."""
    img = sitk.ReadImage(str(path))
    arr = np.squeeze(sitk.GetArrayFromImage(img))
    if arr.ndim != 2:
        raise ValueError(f"2D 프레임이 아닙니다: {path}")
    return arr.astype(np.float32), img.GetSpacing()[:2]

QUALITY_COLOR = {"good": "green", "medium": "orange", "poor": "red"}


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

@torch.no_grad()
def predict_mask(model, frame):
    """원본 크기의 좌심실 예측 마스크(bool)를 돌려준다. 전처리는 datasets.py와 동일."""
    h, w = frame.shape
    x = torch.from_numpy(frame)[None, None]
    x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear",
                      align_corners=False, antialias=True)
    x = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-8)
    logits = model(x.to(DEVICE))                        # (1, 2, 256, 256)
    score = logits[:, 1:2] - logits[:, 0:1]             # 좌심실 점수 - 배경 점수
    score = F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)
    return (score[0, 0] > 0).cpu().numpy()


# ───────────────────────── 시각화 / 지표 ─────────────────────────
def to_rgb(frame):
    f = (frame - frame.min()) / max(float(frame.max() - frame.min()), 1e-8)
    g = (f * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def fill(rgb, mask, color, alpha):
    """마스크 영역을 반투명 색으로 칠한다."""
    out = rgb.astype(np.float32)
    out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.astype(np.uint8)


def outline(rgb, mask, color, r):
    """마스크 가장자리(두께 r픽셀)만 색으로 그린다."""
    m = mask.astype(bool)
    h, w = m.shape
    padded = np.pad(m, r, constant_values=False)
    eroded = np.ones_like(m)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            eroded &= padded[dy:dy + h, dx:dx + w]
    out = rgb.copy()
    out[m & ~eroded] = color
    return out


def dice_iou(gt, pred):
    inter = float((gt & pred).sum())
    total = float(gt.sum() + pred.sum())
    union = float((gt | pred).sum())
    dice = 2 * inter / total if total > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    return dice, iou


def show_image(col, image, caption):
    try:
        col.image(image, caption=caption, width="stretch")
    except Exception:                      # 구버전 Streamlit
        col.image(image, caption=caption, use_container_width=True)


def compute_ef(patient):
    """TODO: 박출률 계산 (Biplane Simpson).

    구현하면 아래 형식으로 돌려주면 화면에 자동 표시된다.
        {"gt":   {"edv": mL, "esv": mL, "ef": %},
         "pred": {"edv": mL, "esv": mL, "ef": %}}
    계산 실패나 미구현이면 None.
    """
    return None


# ───────────────────────── 사이드바 ─────────────────────────
st.sidebar.header("설정")

checkpoints = sorted((ROOT / "runs").glob("*/best.pth"))
if not checkpoints:
    st.error("runs/ 폴더에서 best.pth를 찾지 못했습니다. 먼저 python train.py 로 학습하세요.")
    st.stop()
if not (DATA / "database_nifti").is_dir():
    st.error(f"데이터 폴더를 찾지 못했습니다: {DATA / 'database_nifti'}")
    st.stop()

ckpt_path = st.sidebar.selectbox("모델 체크포인트", checkpoints, index=len(checkpoints) - 1,
                                 format_func=lambda p: p.parent.name)
model, meta = load_model(str(ckpt_path))
split = meta["split"]

show_all = st.sidebar.checkbox("검증 환자 외 전체 환자 보기", value=False)
if show_all:
    patients = [f"patient{i:04d}" for i in range(1, 501)]
else:
    patients = patient_list(split, "validation")
patient = st.sidebar.selectbox("환자 번호", patients, format_func=lambda p: p.replace("patient", ""))
view = st.sidebar.radio("단면", ["4CH", "2CH"], horizontal=True)
phase = st.sidebar.radio("시점", ["ED", "ES"], horizontal=True)
alpha = st.sidebar.slider("마스크 투명도", 0.1, 0.9, 0.45, 0.05)

# ───────────────────────── 본문 ─────────────────────────
st.title("LV Segmentation Demo")
st.caption(f"{patient} · {view} · {phase}   |   모델 {ckpt_path.parent.name} "
           f"(epoch {meta['epoch']}, split={split})")

if patient in patient_list(split, "training"):
    st.warning("이 환자는 학습에 사용되었습니다. 점수가 실제보다 높게 나올 수 있습니다.")

prefix = DATA / "database_nifti" / patient / f"{patient}_{view}_{phase}"
try:
    frame, (sx, sy) = read_nifti(f"{prefix}.nii.gz")
    gt_frame, _ = read_nifti(f"{prefix}_gt.nii.gz")
except Exception as e:
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

gt = gt_frame == 1
pred = predict_mask(model, frame)

base = to_rgb(frame)
r = max(2, min(frame.shape) // 200)
img_original = base
img_gt = outline(fill(base, gt, GT_COLOR, alpha), gt, GT_COLOR, r)
img_both = outline(fill(base, pred, PRED_COLOR, alpha), gt, GT_COLOR, r)

quality = read_quality(DATA / "database_nifti" / patient / f"Info_{view}.cfg")
badge_color = QUALITY_COLOR.get((quality or "").lower(), "gray")
st.markdown(f":{badge_color}-badge[화질 {quality or '정보 없음'}]")

c1, c2, c3 = st.columns(3)
show_image(c1, img_original, "원본")
show_image(c2, img_gt, "원본 + 정답 마스크")
show_image(c3, img_both, "원본 + 정답 + 예측 마스크")
st.markdown("🟩 **정답(GT)** 윤곽선 · 채움  &nbsp;&nbsp; 🟥 **예측** 채움")

# 정확도 (이 영상 한 장 기준)
dice, iou = dice_iou(gt, pred)
area_gt = gt.sum() * sx * sy / 100       # mm² → cm²
area_pred = pred.sum() * sx * sy / 100
st.subheader("정확도")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Dice", f"{dice:.3f}")
m2.metric("IoU", f"{iou:.3f}")
m3.metric("좌심실 면적 (정답)", f"{area_gt:.1f} cm²")
m4.metric("좌심실 면적 (예측)", f"{area_pred:.1f} cm²")

# 박출률 (자리만 잡아 둠)
st.subheader("박출률 (EF)")
ef = compute_ef(patient)
e1, e2, e3 = st.columns(3)
if ef is None:
    e1.metric("정답 기준", "—")
    e2.metric("예측 기준", "—")
    e3.metric("차이", "—")
    st.caption("박출률 계산은 compute_ef()에 구현하면 이 자리에 표시됩니다. "
               "(환자 한 명의 2CH·4CH, ED·ES 네 장을 모두 사용)")
else:
    e1.metric("정답 기준", f"{ef['gt']['ef']:.1f} %")
    e2.metric("예측 기준", f"{ef['pred']['ef']:.1f} %")
    e3.metric("차이", f"{abs(ef['gt']['ef'] - ef['pred']['ef']):.1f} %p")
    st.table({"": ["EDV (mL)", "ESV (mL)"],
              "정답": [f"{ef['gt']['edv']:.1f}", f"{ef['gt']['esv']:.1f}"],
              "예측": [f"{ef['pred']['edv']:.1f}", f"{ef['pred']['esv']:.1f}"]})