"""좌심실 분할 모델 비교 (Streamlit)

저장소 루트(train.py, models.py가 있는 폴더)에 두고 실행:
    streamlit run app.py

사용법
- 아래 MODELS에 비교할 모델 5개의 이름과 체크포인트(best.pth) 경로를 직접 입력한다.
  경로는 저장소 폴더 기준 상대 경로 또는 절대 경로. 비워 두면 '예측 결과 자리'로 표시된다.
- 사이드바에서 환자, 단면, 시점을 고르면 5개 모델의 결과가 한 화면에 세로로 나열된다.
"""
import html
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import streamlit as st
import torch
import torch.nn.functional as F

from models import build_model, cfg

# ───────────────────────── 여기만 수정하세요 ─────────────────────────
MODELS = [
    {"name": "U-Net",      "path": "runs/폴더이름/best.pth"},
    {"name": "DeepLabV3+", "path": "runs/폴더이름/best.pth"},
    {"name": "모델 3",      "path": ""},
    {"name": "모델 4",      "path": ""},
    {"name": "모델 5",      "path": ""},
]
PATIENT_IDS = range(401, 451)   # 사이드바에 보여 줄 환자 번호 (팀 분할의 검증 환자)
# ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
DATA = ROOT / cfg["root"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZE = 256        # datasets.py와 같은 입력 크기
ALPHA = 0.45      # 마스크 투명도

GT_COLOR = (40, 220, 90)      # 정답(GT): 초록
PRED_COLOR = (60, 120, 230)   # 예측: 파랑
PHASE_KO = {"ED": "이완기", "ES": "수축기"}
QUALITY_COLOR = {"good": "green", "medium": "orange", "poor": "red"}

LEGEND_HTML = (
    "<div style='text-align:right;font-size:.85rem;padding-top:.9rem'>"
    "<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
    "background:#3c78e6;margin-right:5px;vertical-align:-1px'></span>예측"
    "&nbsp;&nbsp;&nbsp;"
    "<span style='display:inline-block;width:12px;height:12px;border-radius:3px;box-sizing:border-box;"
    "border:2px solid #28dc5a;margin-right:5px;vertical-align:-1px'></span>정답 윤곽</div>"
)

st.set_page_config(page_title="좌심실 분할 모델 비교", layout="wide")


# ───────────────────────── 데이터 / 모델 ─────────────────────────
def patient_list(split, name):
    """datasets.py와 같은 규칙으로 분할별 환자 목록을 만든다."""
    if split == "team":
        ranges = {"training": (1, 401), "validation": (401, 451), "testing": (451, 501)}
        return [f"patient{i:04d}" for i in range(*ranges[name])]
    return (DATA / "database_split" / f"subgroup_{name}.txt").read_text().split()


def training_patients(split):
    try:
        return set(patient_list(split, "training"))
    except FileNotFoundError:
        return set()


@st.cache_resource(show_spinner="모델 불러오는 중...")
def load_model(path, mtime):
    """mtime은 파일이 바뀌면 캐시를 새로 만들기 위한 값."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    arch = ckpt.get("arch", "unet")
    model = build_model(arch, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    meta = {"arch": arch, "epoch": ckpt.get("epoch"), "split": ckpt.get("split") or "official"}
    return model, meta


def read_nifti(path):
    """2D 프레임 배열(H, W)과 픽셀 간격(sx, sy, mm)을 돌려준다."""
    img = sitk.ReadImage(str(path))
    arr = np.squeeze(sitk.GetArrayFromImage(img))
    if arr.ndim != 2:
        raise ValueError(f"2D 프레임이 아닙니다: {path}")
    return arr.astype(np.float32), img.GetSpacing()[:2]


def read_cfg(cfg_path):
    """Info_*.cfg를 {키: 값} 딕셔너리로 읽는다. 파일이 없으면 빈 딕셔너리."""
    info = {}
    try:
        for line in Path(cfg_path).read_text().splitlines():
            key, _, value = line.partition(":")
            if value:
                info[key.strip()] = value.strip()
    except FileNotFoundError:
        pass
    return info


@torch.no_grad()
def predict_mask(model, frame):
    """원본 크기의 좌심실 예측 마스크(bool). 전처리는 datasets.py와 동일."""
    h, w = frame.shape
    x = torch.from_numpy(frame)[None, None]
    x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear",
                      align_corners=False, antialias=True)
    x = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-8)
    logits = model(x.to(DEVICE))                        # (1, 2, 256, 256)
    score = logits[:, 1:2] - logits[:, 0:1]             # 좌심실 점수 - 배경 점수
    score = F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)
    return (score[0, 0] > 0).cpu().numpy()


@st.cache_data(show_spinner=False)
def cached_prediction(path, mtime, patient, view, phase):
    """같은 모델, 환자, 단면, 시점이면 다시 계산하지 않는다."""
    model, _ = load_model(path, mtime)
    frame, _ = read_nifti(DATA / "database_nifti" / patient / f"{patient}_{view}_{phase}.nii.gz")
    return predict_mask(model, frame)


def compute_ef(patient, ckpt_path, mtime):
    """TODO: 박출률(%) 계산 (Biplane Simpson).

    예측 마스크 네 장은 cached_prediction(ckpt_path, mtime, patient, view, phase)로
    view in ("2CH", "4CH"), phase in ("ED", "ES") 조합을 불러오고,
    픽셀 간격은 read_nifti()가 돌려주는 값을 쓴다.
    반환: 예측 기준 EF(%) 숫자. 계산 실패나 미구현이면 None.
    """
    return None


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


def show_image(col, image):
    try:
        col.image(image, width="stretch")
    except Exception:                      # 구버전 Streamlit
        col.image(image, use_container_width=True)


def placeholder(col, w, h, reason):
    col.markdown(
        f"<div style='aspect-ratio:{w}/{h};display:flex;flex-direction:column;align-items:center;"
        "justify-content:center;gap:4px;border:1px dashed rgba(128,128,128,.55);border-radius:6px;"
        "background:rgba(128,128,128,.07);color:rgb(128,128,128);text-align:center;padding:8px'>"
        f"<div>예측 결과 자리</div><div style='font-size:.75rem'>{html.escape(reason)}</div></div>",
        unsafe_allow_html=True)


def fmt_pct(value):
    try:
        return f"{float(value):.0f}%"
    except (TypeError, ValueError):
        return "—"


# ───────────────────────── 사이드바 ─────────────────────────
if not (DATA / "database_nifti").is_dir():
    st.error(f"데이터 폴더를 찾지 못했습니다: {DATA / 'database_nifti'}")
    st.stop()

st.sidebar.header("설정")
patient = st.sidebar.selectbox("환자 번호", [f"patient{i:04d}" for i in PATIENT_IDS])
view = st.sidebar.radio("단면", ["2CH", "4CH"], index=1)
phase = st.sidebar.radio("시점", ["ED", "ES"], format_func=lambda p: f"{PHASE_KO[p]} ({p})")

# ───────────────────────── 공통 데이터 (모델과 무관) ─────────────────────────
folder = DATA / "database_nifti" / patient
try:
    frame, (sx, sy) = read_nifti(folder / f"{patient}_{view}_{phase}.nii.gz")
    gt_frame, _ = read_nifti(folder / f"{patient}_{view}_{phase}_gt.nii.gz")
except Exception as e:
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

gt = gt_frame == 1
info = read_cfg(folder / f"Info_{view}.cfg")
quality = info.get("ImageQuality")
badge_color = QUALITY_COLOR.get((quality or "").lower(), "gray")
official = f"공식 {fmt_pct(info.get('LVef'))}"

base = to_rgb(frame)
r = max(2, min(frame.shape) // 200)
img_original = base
img_gt = fill(base, gt, GT_COLOR, ALPHA)
h, w = frame.shape

# ───────────────────────── 본문 ─────────────────────────
head, legend = st.columns([3, 1])
head.markdown("## 좌심실 분할 모델 비교")
legend.markdown(LEGEND_HTML, unsafe_allow_html=True)
st.markdown(f"**{patient}** · {view} · {PHASE_KO[phase]} ({phase}) &nbsp; "
            f":{badge_color}-badge[화질 {quality or '정보 없음'}]")
st.divider()

for n, spec in enumerate(MODELS):
    st.markdown(f"#### {spec['name']}")
    c1, c2, c3, cm = st.columns([1, 1, 1, 0.55], gap="medium")
    c1.caption("원본")
    show_image(c1, img_original)
    c2.caption("정답 (GT)")
    show_image(c2, img_gt)
    c3.caption("예측 + 정답 윤곽")

    # 이 모델의 체크포인트 불러오기
    pred, meta, ckpt, mtime, reason = None, None, None, None, None
    path = (spec.get("path") or "").strip()
    if not path:
        reason = "체크포인트 미설정"
    else:
        ckpt = Path(path) if Path(path).is_absolute() else ROOT / path
        if not ckpt.is_file():
            reason = f"파일 없음: {path}"
        else:
            try:
                mtime = ckpt.stat().st_mtime
                pred = cached_prediction(str(ckpt), mtime, patient, view, phase)
                meta = load_model(str(ckpt), mtime)[1]
            except Exception as e:
                pred, reason = None, f"불러오기 실패: {e}"

    if pred is None:
        placeholder(c3, w, h, reason)
        cm.metric("정확도 (Dice)", "—")
        cm.caption(f"{view} {PHASE_KO[phase]}")
        cm.metric("박출률", "—")
        cm.caption(official)
    else:
        show_image(c3, outline(fill(base, pred, PRED_COLOR, ALPHA), gt, GT_COLOR, r))
        dice, iou = dice_iou(gt, pred)
        area_gt = gt.sum() * sx * sy / 100       # mm² → cm²
        area_pred = pred.sum() * sx * sy / 100
        ef = compute_ef(patient, str(ckpt), mtime)
        cm.metric("정확도 (Dice)", f"{dice * 100:.1f}%")
        cm.caption(f"{view} {PHASE_KO[phase]} · IoU {iou * 100:.1f}%")
        cm.metric("박출률", "—" if ef is None else f"{ef:.1f}%")
        cm.caption(official)
        cm.caption(f"면적 정답 {area_gt:.1f} · 예측 {area_pred:.1f} cm²")
        cm.caption(f"{meta['arch']} · epoch {meta['epoch']}")
        if patient in training_patients(meta["split"]):
            cm.caption("⚠ 학습에 사용된 환자")

    if n < len(MODELS) - 1:
        st.divider()

st.caption("박출률은 보정 전 값입니다. 교육용 프로젝트이며 의료 진단에 사용할 수 없습니다.")
