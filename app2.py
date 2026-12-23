"""LV Segmentation Demo (Streamlit)

저장소 루트(train.py, models.py가 있는 폴더)에 두고 실행:
    streamlit run app2.py

사용법
- 아래 MODELS에 모델 5개의 이름, 구조(arch), 체크포인트(best.pth) 경로를 적는다.
- 사이드바에서 모델 하나를 고르면 그 모델의 결과가, '전체 비교'를 고르면 5개가 한 화면에 나온다.

필요 조건
- runs/<실행폴더>/best.pth  (train.py가 만든 체크포인트)
- data/CAMUS_public/database_nifti  (config.yaml의 root)
"""
import base64
import html
from io import BytesIO
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import SimpleITK as sitk
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from models import cfg

# ───────────────────────── 여기만 수정하세요 ─────────────────────────
# arch: segmentation_models_pytorch의 구조 이름 (unet, deeplabv3plus, unetplusplus, fpn, ...)
# path: 저장소 폴더 기준 경로 또는 절대 경로. 비워 두면 '예측 결과 자리'로 표시된다.
MODELS = [
    {"name": "U-Net",      "arch": "unet",          "path": "runs/20261222_163745_538596/best.pth"},
    {"name": "DeepLabV3+", "arch": "deeplabv3plus", "path": ""},
    {"name": "모델 3",      "arch": "",              "path": ""},
    {"name": "모델 4",      "arch": "",              "path": ""},
    {"name": "모델 5",      "arch": "",              "path": ""},
]
# ─────────────────────────────────────────────────────────────────────
ALL = "전체 비교"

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
def load_model(path, arch):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = smp.create_model(arch, cfg["encoder"], encoder_weights=None,
                             in_channels=1, classes=cfg["classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    meta = {"epoch": ckpt.get("epoch"), "split": ckpt.get("split") or "official"}
    return model, meta


def open_model(spec):
    """(meta, 못 연 이유). 열었으면 이유는 None, 못 열었으면 meta가 None."""
    if not spec["path"]:
        return None, "체크포인트 미설정"
    path = ROOT / spec["path"]
    if not path.is_file():
        return None, f"파일 없음: {spec['path']}"
    try:
        return load_model(str(path), spec["arch"])[1], None
    except Exception as e:
        return None, f"불러오기 실패: {(str(e) or type(e).__name__).splitlines()[0]}"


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


@st.cache_data(show_spinner="예측 중...")
def predict_frame(path, arch, patient, view, phase):
    """같은 모델과 영상이면 다시 계산하지 않는다."""
    frame, _ = read_nifti(frame_path(patient, view, phase))
    return predict_mask(load_model(path, arch)[0], frame)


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


N = 20              # Simpson 디스크의 개수


def discs(mask, spacing):
    if not mask.any():
        raise ValueError("빈 마스크")
    sx, sy = spacing
    pts = np.argwhere(mask) * [sy, sx]
    pts = pts - pts.mean(axis=0)
    axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    if axis[0] < 0:
        axis = -axis
    t = pts @ axis
    length = np.ptp(t)
    layer = np.minimum(((t - t.min()) / length * N).astype(int), N - 1)
    area = np.bincount(layer, minlength=N) * sx * sy
    return area / (length / N), length


def volume(mask4, sp4, mask2, sp2):
    a, l4 = discs(mask4, sp4)
    b, l2 = discs(mask2, sp2)
    return np.pi / 4 * (a * b).sum() * max(l4, l2) / N / 1000


def biplane(load):
    """load(view, phase) → (좌심실 마스크, 픽셀 간격)으로 EDV, ESV, EF를 구한다."""
    edv, esv = (volume(*load("4CH", phase), *load("2CH", phase)) for phase in ("ED", "ES"))
    return {"edv": edv, "esv": esv, "ef": (edv - esv) / edv * 100}


def compute_ef(patient, path, arch):
    """정답과 예측의 박출률 (Biplane Simpson, 보정 전). 마스크가 비었거나 파일이 없으면 None."""
    def gt(view, phase):
        labels, spacing = read_nifti(frame_path(patient, view, phase, "_gt"))
        return labels == 1, spacing

    def pred(view, phase):
        return (predict_frame(path, arch, patient, view, phase),
                read_nifti(frame_path(patient, view, phase))[1])

    try:
        return {"gt": biplane(gt), "pred": biplane(pred)}
    except (ValueError, RuntimeError):     # 빈 마스크, 읽을 수 없는 파일
        return None


# ───────────────────────── 전체 비교 화면 ─────────────────────────
STYLE = """<style>
.block-container{padding:3.2rem 2.5rem 1rem}
.block-container table{width:100%;word-break:keep-all}
.lv-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;margin-bottom:12px}
.lv-head b{font-size:1.6rem}.lv-head .legend{margin-left:auto}
.lv-head i{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 6px 0 14px;box-sizing:border-box}
.lv-strip{display:grid;grid-template-columns:repeat(5,1fr);background:#000;color:#fff;border-radius:8px;overflow:hidden;margin-bottom:2rem}
.lv-strip>div+div{border-left:1px solid #3a3d47}.lv-strip img{width:100%;display:block}
.lv-cap{display:flex;justify-content:space-between;gap:8px;padding:8px 12px;background:#181a21;font-size:.9rem}
.lv-none{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;padding:8px;color:#b4b8c4;text-align:center}
.lv-none small{overflow-wrap:anywhere}
</style>"""


def data_uri(rgb):
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def show_comparison(opened, base, gt, img_gt, r, patient, view, phase, alpha, quality, official):
    """위: 모델별 예측을 이어 붙인 한 줄, 아래: 원본, 정답, 비교 표."""
    h, w = gt.shape
    cells, rows = "", ""
    for spec, meta, reason in opened:
        name, score, line = html.escape(spec["name"]), "—", "— | — | — | —"
        if meta is None:
            body = (f"<div class='lv-none' style='aspect-ratio:{w}/{h}'>예측 결과 자리"
                    f"<small>{html.escape(reason)}</small></div>")
        else:
            path = str(ROOT / spec["path"])
            pred = predict_frame(path, spec["arch"], patient, view, phase)
            dice, iou = dice_iou(gt, pred)
            ef = compute_ef(patient, path, spec["arch"])
            value = f"{ef['pred']['ef']:.1f}%" if ef else "—"
            gap = f"{ef['pred']['ef'] - official:+.1f}%p" if ef and official is not None else "—"
            score, line = f"{dice:.3f}", f"{dice:.3f} | {iou:.3f} | {value} | {gap}"
            overlay = outline(fill(base, pred, PRED_COLOR, alpha), gt, GT_COLOR, r)
            body = f"<img alt='{name} 예측과 정답 윤곽' src='{data_uri(overlay)}'>"
        cells += f"<div><div class='lv-cap'><b>{name}</b><span>Dice {score}</span></div>{body}</div>"
        rows += f"| {name} | {line} |\n"

    st.markdown(STYLE + "<div class='lv-head'><b>LV Segmentation Demo</b>"
                f"<span>{patient} · {view} · {phase} | {ALL} | 화질 {html.escape(quality or '정보 없음')}</span>"
                "<span class='legend'><i style='background:#ff4646'></i>예측"
                "<i style='border:3px solid #28dc5a'></i>정답 윤곽</span></div>"
                f"<div class='lv-strip'>{cells}</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 1.5])
    for column, title, image in ((c1, "원본", base), (c2, "정답 (GT)", img_gt)):
        column.markdown(f"**{title}**")
        show_image(column, image, None)
    gap_title = "공식 EF와 차이" if official is None else f"공식 {official:.0f}%와 차이"
    c3.markdown(f"**모델 비교**\n\n| 모델 | Dice | IoU | 박출률 | {gap_title} |\n"
                f"|:--|--:|--:|--:|--:|\n{rows}")
    st.caption("Dice와 IoU는 지금 보는 영상 한 장 기준, 박출률은 2CH·4CH의 ED·ES 네 장으로 구한 보정 전 값입니다. "
               "교육용 프로젝트이며 의료 진단에 사용할 수 없습니다.")


# ───────────────────────── 사이드바 ─────────────────────────
st.sidebar.header("설정")

if not (DATA / "database_nifti").is_dir():
    st.error(f"데이터 폴더를 찾지 못했습니다: {DATA / 'database_nifti'}")
    st.stop()

choice = st.sidebar.selectbox("모델", [spec["name"] for spec in MODELS] + [ALL])
opened = [(spec, *open_model(spec)) for spec in MODELS if choice in (ALL, spec["name"])]
# 환자 목록은 열린 첫 모델의 분할을 따른다. 전체 비교에서 열린 모델이 없으면 팀 분할.
split = next((meta["split"] for _, meta, _ in opened if meta), "team")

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
if choice != ALL:
    spec, meta, reason = opened[0]
    st.title("LV Segmentation Demo")
    if meta is None:
        st.error(f"{choice} 모델을 열 수 없습니다. {reason}")
        st.stop()
    st.caption(f"{patient} · {view} · {phase}   |   모델 {choice} "
               f"(epoch {meta['epoch']}, split={split})")

trained = [spec["name"] for spec, meta, _ in opened
           if meta and patient in patient_list(meta["split"], "training")]
if trained:
    st.warning(f"이 환자는 학습에 사용되었습니다 ({', '.join(trained)}). 점수가 실제보다 높게 나올 수 있습니다.")

try:
    frame, (sx, sy) = read_nifti(frame_path(patient, view, phase))
    gt_frame, _ = read_nifti(frame_path(patient, view, phase, "_gt"))
except Exception as e:
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

gt = gt_frame == 1
base = to_rgb(frame)
r = max(2, min(frame.shape) // 200)
img_original = base
img_gt = outline(fill(base, gt, GT_COLOR, alpha), gt, GT_COLOR, r)
info = DATA / "database_nifti" / patient / f"Info_{view}.cfg"
quality = read_info(info, "ImageQuality")

if choice == ALL:
    official = read_info(info, "EF")
    show_comparison(opened, base, gt, img_gt, r, patient, view, phase, alpha, quality,
                    float(official) if official else None)
    st.stop()

model_path = str(ROOT / spec["path"])
pred = predict_frame(model_path, spec["arch"], patient, view, phase)
img_both = outline(fill(base, pred, PRED_COLOR, alpha), gt, GT_COLOR, r)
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

# 박출률 (Biplane Simpson, 보정 전)
st.subheader("박출률 (EF)")
ef = compute_ef(patient, model_path, spec["arch"])
e1, e2, e3 = st.columns(3)
if ef is None:
    e1.metric("정답 기준", "—")
    e2.metric("예측 기준", "—")
    e3.metric("차이", "—")
    st.caption("박출률을 계산할 수 없습니다. 2CH·4CH의 ED·ES 네 장이 모두 있고, "
               "네 장 모두 좌심실이 표시되어야 합니다.")
else:
    e1.metric("정답 기준", f"{ef['gt']['ef']:.1f} %")
    e2.metric("예측 기준", f"{ef['pred']['ef']:.1f} %")
    e3.metric("차이", f"{abs(ef['gt']['ef'] - ef['pred']['ef']):.1f} %p")
    st.table({"": ["EDV (mL)", "ESV (mL)"],
              "정답": [f"{ef['gt']['edv']:.1f}", f"{ef['gt']['esv']:.1f}"],
              "예측": [f"{ef['pred']['edv']:.1f}", f"{ef['pred']['esv']:.1f}"]})