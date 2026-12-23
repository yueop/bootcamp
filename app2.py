"""LV Segmentation Demo (Streamlit)

저장소 루트(train.py, models.py가 있는 폴더)에 두고 실행:
    streamlit run app2.py

사용법
- 아래 MODEL에 모델 이름과 체크포인트(best.pth) 경로를, PATIENT_IDS에 볼 환자 번호를 적는다.

필요 조건
- runs/<실행폴더>/best.pth  (train.py가 만든 체크포인트)
- data/CAMUS_public/database_nifti  (config.yaml의 root)
"""
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import SimpleITK as sitk
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from axis_mask import draw_axis            # 장축 그리기는 axis_mask.py에서 고친다
from models import build_model, cfg
from simpson import biplane_ef             # 박출률 계산은 simpson.py에서 고친다

# ───────────────────────── 여기만 수정하세요 ─────────────────────────
# [1] 모델: path는 저장소 폴더 기준 경로 또는 절대 경로.
#     모델 구조(U-Net, DeepLabV3+ 등)와 클래스 수(2 또는 4)는 가중치를 보고 자동으로 찾는다.
#     256이 아닌 크기로 학습한 모델은 "size": 384 처럼 입력 크기를 함께 적는다.
MODEL = {"name": "U-Net", "path": "runs/20261222_163745_538596/best.pth"}

# [2] 테스트 대상 환자: 사이드바에 보여 줄 환자 번호
#     범위로 지정: range(401, 451) → 401~450번   /   직접 지정: [401, 408, 420]
PATIENT_IDS = range(401, 451)
# ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
DATA = ROOT / cfg["root"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZE = 256  # datasets.py와 같은 입력 크기
VIEW_SIZE = (640, 528)  # 화면에 보여 줄 사진 크기 (가로, 세로), 모든 환자 공통

# (라벨 번호, 이름, 색) 정답과 예측에 같은 색을 쓴다
LABELS = [(1, "좌심실", (27, 220, 190)), (2, "심근", (255, 170, 60)), (3, "좌심방", (235, 105, 180))]

st.set_page_config(page_title="LV Segmentation Demo", layout="wide")


# ───────────────────────── 데이터 / 모델 ─────────────────────────
def training_patients(split):
    """학습에 쓴 환자 목록. datasets.py와 같은 규칙이며, 분할 파일이 없으면 빈 목록."""
    if split == "team":
        return [f"patient{i:04d}" for i in range(1, 401)]
    try:
        return (DATA / "database_split" / "subgroup_training.txt").read_text().split()
    except FileNotFoundError:
        return []


ARCHITECTURES = ("unet", "deeplabv3plus", "unetplusplus", "manet", "linknet", "fpn", "pspnet",
                 "deeplabv3", "pan", "upernet", "segformer", "dpt")


def match_model(state, arch, classes):
    """가중치의 이름과 크기가 모두 맞는 (모델, 구조 이름)을 찾는다. 없으면 (None, None)."""
    if arch:                               # train.py가 적어 둔 구조는 models.py로 먼저 만든다
        try:
            model = build_model(arch=arch, classes=classes, pretrained=False)
            model.load_state_dict(state)
            return model, arch
        except Exception:
            pass
    for name in ARCHITECTURES:
        try:
            model = smp.create_model(name, cfg["encoder"], encoder_weights=None,
                                     in_channels=1, classes=classes)
            model.load_state_dict(state)
            return model, name
        except Exception:                  # 구조가 다르면 다음 후보
            continue
    return None, None


@st.cache_resource(show_spinner="모델 불러오는 중...")
def load_model(path, mtime, size):
    """(모델, meta). 열 수 없으면 (None, 이유). mtime은 파일이 바뀌면 다시 읽기 위한 값."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        info = ckpt if "state_dict" in ckpt else {}
        state = {k.removeprefix("module.").removeprefix("net."): v
                 for k, v in ckpt.get("state_dict", ckpt).items()}
    except Exception as e:
        return None, f"파일을 읽지 못함: {(str(e) or type(e).__name__).splitlines()[0]}"
    head = state.get("segmentation_head.0.bias")           # 출력층의 크기 = 클래스 수
    classes = cfg["classes"] if head is None else len(head)
    model, arch = match_model(state, info.get("arch"), classes)
    if model is None:
        return None, f"맞는 모델 구조를 찾지 못함 (인코더 {cfg['encoder']}, 클래스 {classes}개 기준)"
    model.to(DEVICE).eval()
    return model, {"arch": arch, "epoch": info.get("epoch", "?"), "split": info.get("split") or "official",
                   "classes": classes, "size": size or info.get("size") or info.get("image_size") or SIZE,
                   "source": (path, mtime, size)}


def open_model(spec):
    """(meta, 못 연 이유). 열었으면 이유는 None, 못 열었으면 meta가 None."""
    if not spec["path"]:
        return None, "체크포인트 미설정"
    path = ROOT / spec["path"]
    if not path.is_file():
        return None, f"파일 없음: {spec['path']}"
    model, result = load_model(str(path), path.stat().st_mtime, spec.get("size"))
    return (None, result) if model is None else (result, None)


def frame_path(patient, view, phase, suffix=""):
    return DATA / "database_nifti" / patient / f"{patient}_{view}_{phase}{suffix}.nii.gz"


def read_nifti(path):
    """2D 프레임 배열(H, W)과 픽셀 간격(sx, sy, mm)을 돌려준다."""
    img = sitk.ReadImage(str(path))
    arr = np.squeeze(sitk.GetArrayFromImage(img))
    if arr.ndim != 2:
        raise ValueError(f"2D 프레임이 아닙니다: {path}")
    return arr.astype(np.float32), img.GetSpacing()[:2]

QUALITY_COLOR = {"good": "green", "medium": "orange", "poor": "red"}


def read_info(cfg_path, name):
    """Info_*.cfg에서 name 항목(ImageQuality, EF 등)의 값을 읽는다. 없으면 None."""
    try:
        for line in Path(cfg_path).read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == name:
                return value.strip()
    except FileNotFoundError:
        pass
    return None

@torch.no_grad()
def predict_labels(model, frame, size):
    """원본 크기의 라벨 번호 예측(0 배경, 1 좌심실, 2 심근, 3 좌심방). 전처리는 datasets.py와 동일."""
    x = torch.from_numpy(frame)[None, None]
    x = F.interpolate(x, size=(size, size), mode="bilinear",
                      align_corners=False, antialias=True)
    x = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-8)
    logits = model(x.to(DEVICE))                        # (1, 클래스 수, size, size)
    logits = F.interpolate(logits, size=frame.shape, mode="bilinear", align_corners=False)
    return logits[0].argmax(0).cpu().numpy()


@st.cache_data(show_spinner="예측 중...")
def predict_frame(source, patient, view, phase):
    """같은 모델과 영상이면 다시 계산하지 않는다."""
    frame, _ = read_nifti(frame_path(patient, view, phase))
    model, meta = load_model(*source)
    return predict_labels(model, frame, meta["size"])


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


def dice_iou(gt, pred):
    inter = float((gt & pred).sum())
    total = float(gt.sum() + pred.sum())
    union = float((gt | pred).sum())
    dice = 2 * inter / total if total > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    return dice, iou


def label_scores(pred, classes):
    """구조별 (Dice, IoU). 모델이 배우지 않은 구조는 None."""
    return [dice_iou(gt_labels == value, pred == value) if value < classes else None
            for value, _, _ in LABELS]


def same_size(rgb):
    """비율을 유지한 채 모든 사진을 VIEW_SIZE로 맞춘다. 남는 곳은 검은색."""
    return ImageOps.pad(Image.fromarray(rgb), VIEW_SIZE, color=(0, 0, 0))


def show_image(col, image, caption):
    image = same_size(image)
    try:
        col.image(image, caption=caption, width="stretch")
    except Exception:                      # 구버전 Streamlit
        col.image(image, caption=caption, use_container_width=True)


def compute_ef(patient, source=None):
    """simpson.py로 구한 박출률. source가 없으면 정답 마스크, 있으면 그 모델의 예측으로 구한다.
    영상 파일이 없거나 마스크가 비었으면 None."""
    def load(view, phase):
        if source:
            return (predict_frame(source, patient, view, phase) == 1,
                    read_nifti(frame_path(patient, view, phase))[1])
        labels, spacing = read_nifti(frame_path(patient, view, phase, "_gt"))
        return labels == 1, spacing

    try:
        return biplane_ef(load)
    except (ValueError, RuntimeError):     # 빈 마스크, 읽을 수 없는 파일
        return None


def ef_badge(ef):
    """박출률 구간 표시: 50 이상 보존(정상), 40 이상 50 미만 경도 저하, 40 미만 저하"""
    ef = round(ef, 1)                      # 화면에 보이는 숫자와 구간이 어긋나지 않게
    if ef >= 50:
        return ":green-badge[보존(정상)]"
    return ":yellow-badge[경도 저하]" if ef >= 40 else ":red-badge[저하]"


def paint(labels, alpha):
    """원본 위에 체크한 구조를 칠한다."""
    image = base
    for value, _, color in shown:
        image = fill(image, labels == value, color, alpha)
    return image


def draw_prediction(pred):
    """원본 위에 예측을 칠하고, 체크했으면 예측 좌심실의 장축을 그린다.
    예측은 모델이 학습한 구조만 칠해진다. 4클래스 모델이면 심근과 좌심방도 칠해진다."""
    image = paint(pred, pred_alpha)
    return draw_axis(image, pred == 1, (sx, sy), r, pred_alpha) if show_axis else image


def legend():
    chip = "<i style='display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 6px 0 14px;background:rgb{}'></i>{}"
    items = [chip.format(color, name) for _, name, color in shown]
    if show_axis:
        items.append(chip.format((255, 225, 0), "예측 장축"))
    return "".join(items)


# ───────────────────────── 사이드바 ─────────────────────────
st.sidebar.header("설정")

if not (DATA / "database_nifti").is_dir():
    st.error(f"데이터 폴더를 찾지 못했습니다: {DATA / 'database_nifti'}")
    st.stop()

patients = [f"patient{i:04d}" for i in PATIENT_IDS]
patient = st.sidebar.selectbox("환자 번호", patients, format_func=lambda p: p.replace("patient", ""))
view = st.sidebar.radio("단면", ["4CH", "2CH"], horizontal=True)
phase = st.sidebar.radio("시점", ["ED", "ES"], horizontal=True)
st.sidebar.markdown("표시할 구조")
shown = [label for label in LABELS if st.sidebar.checkbox(label[1], value=True)]
show_axis = st.sidebar.checkbox("예측 장축 표시", value=True)
gt_alpha = st.sidebar.slider("정답 마스크 투명도", 0.0, 1.0, 0.45, 0.05)
pred_alpha = st.sidebar.slider("예측 마스크 투명도", 0.0, 1.0, 0.45, 0.05)

# ───────────────────────── 본문 ─────────────────────────
st.title("LV Segmentation Demo")
meta, reason = open_model(MODEL)
if meta is None:
    st.error(f"{MODEL['name']} 모델을 열 수 없습니다. {reason}")
    st.stop()
st.caption(f"{patient} · {view} · {phase}   |   모델 {MODEL['name']} "
           f"({meta['arch']}, {meta['classes']}클래스, 입력 {meta['size']}, epoch {meta['epoch']}, split={meta['split']})")

if patient in training_patients(meta["split"]):
    st.warning("이 환자는 학습에 사용되었습니다. 점수가 실제보다 높게 나올 수 있습니다.")

try:
    frame, (sx, sy) = read_nifti(frame_path(patient, view, phase))
    gt_frame, _ = read_nifti(frame_path(patient, view, phase, "_gt"))
except Exception as e:
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

gt_labels = gt_frame.astype(int)
base = to_rgb(frame)
r = max(2, min(frame.shape) // 200)
img_original = base
img_gt = paint(gt_labels, gt_alpha)
info = DATA / "database_nifti" / patient / f"Info_{view}.cfg"
quality = read_info(info, "ImageQuality")

pred = predict_frame(meta["source"], patient, view, phase)
badge_color = QUALITY_COLOR.get((quality or "").lower(), "gray")
st.markdown(f":{badge_color}-badge[화질 {quality or '정보 없음'}]")

c1, c2, c3 = st.columns(3)
show_image(c1, img_original, "원본")
show_image(c2, img_gt, "원본 + 정답 마스크")
show_image(c3, draw_prediction(pred), "원본 + 예측 마스크")
st.markdown(legend(), unsafe_allow_html=True)
if meta["classes"] < 4:
    st.caption("이 모델은 좌심실만 학습했습니다.")

# 구조별 정확도 (이 영상 한 장 기준)
st.subheader("구조별 정확도")
cm2 = sx * sy / 100                        # 픽셀 하나의 넓이 (cm²)
scores = label_scores(pred, meta["classes"])
st.table({"구조": [name for _, name, _ in LABELS],
          "Dice": [f"{x[0]:.3f}" if x else "—" for x in scores],
          "IoU": [f"{x[1]:.3f}" if x else "—" for x in scores],
          "면적 (정답)": [f"{(gt_labels == value).sum() * cm2:.1f} cm²" for value, _, _ in LABELS],
          "면적 (예측)": [f"{(pred == value).sum() * cm2:.1f} cm²" if x else "—"
                      for (value, _, _), x in zip(LABELS, scores)]})

# 박출률 (계산은 simpson.py)
st.subheader("박출률 (EF)")
ef = {"gt": compute_ef(patient), "pred": compute_ef(patient, meta["source"])}
e1, e2, e3 = st.columns(3)
if None in ef.values():
    e1.metric("정답 기준", "—")
    e2.metric("예측 기준", "—")
    e3.metric("차이", "—")
    st.caption("박출률을 계산할 수 없습니다. 2CH·4CH의 ED·ES 네 장이 모두 있고, "
               "네 장 모두 좌심실이 표시되어야 합니다.")
else:
    e1.metric("정답 기준", f"{ef['gt']['ef']:.1f} %")
    e2.metric("예측 기준", f"{ef['pred']['ef']:.1f} %")
    e1.markdown(ef_badge(ef["gt"]["ef"]))
    e2.markdown(ef_badge(ef["pred"]["ef"]))
    e3.metric("차이", f"{abs(ef['gt']['ef'] - ef['pred']['ef']):.1f} %p")
    st.table({"": ["EDV (mL)", "ESV (mL)"],
              "정답": [f"{ef['gt']['edv']:.1f}", f"{ef['gt']['esv']:.1f}"],
              "예측": [f"{ef['pred']['edv']:.1f}", f"{ef['pred']['esv']:.1f}"]})

st.caption("교육용 프로젝트이며 의료 진단에 사용할 수 없습니다.")
