"""LV Segmentation Demo (Streamlit)

저장소 루트(train.py, models.py가 있는 폴더)에 두고 실행:
    streamlit run app2.py

사용법
- 아래 MODELS에 모델 5개의 이름과 체크포인트(best.pth) 경로를, PATIENT_IDS에 볼 환자 번호를 적는다.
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
from PIL import Image, ImageOps

from axis_mask import draw_axis            # 장축 그리기는 axis_mask.py에서 고친다
from models import build_model, cfg
from simpson import biplane_ef             # 박출률 계산은 simpson.py에서 고친다

# ───────────────────────── 여기만 수정하세요 ─────────────────────────
# [1] 모델: path는 저장소 폴더 기준 경로 또는 절대 경로. 비워 두면 '예측 결과 자리'로 표시된다.
#     모델 구조(U-Net, DeepLabV3+ 등)와 클래스 수(2 또는 4)는 가중치를 보고 자동으로 찾는다.
#     256이 아닌 크기로 학습한 모델은 "size": 384 처럼 입력 크기를 함께 적는다.
MODELS = [
    {"name": "U-Net",      "path": "runs/20261222_163745_538596/best.pth"},
    {"name": "DeepLabV3+", "path": ""},
    {"name": "모델 3",      "path": ""},
    {"name": "모델 4",      "path": ""},
    {"name": "모델 5",      "path": ""},
]

# [2] 테스트 대상 환자: 사이드바에 보여 줄 환자 번호
#     범위로 지정: range(401, 451) → 401~450번   /   직접 지정: [401, 408, 420]
PATIENT_IDS = range(401, 451)
# ─────────────────────────────────────────────────────────────────────
ALL = "전체 비교"

ROOT = Path(__file__).resolve().parent
DATA = ROOT / cfg["root"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIZE = 256  # datasets.py와 같은 입력 크기
VIEW_SIZE = (640, 528)  # 화면에 보여 줄 사진 크기 (가로, 세로), 모든 환자 공통

# (라벨 번호, 이름, 색)
LABELS = [(1, "좌심실", (27, 220, 190)), (2, "심근", (255, 170, 60)), (3, "좌심방", (235, 105, 180))]
GT_LINE = (255, 255, 255)    # 예측 위에 겹치는 정답 윤곽선: 흰색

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
            model = build_model(arch, pretrained=False)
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


def outline(rgb, labels, values, color, r):
    """values에 있는 구조의 경계(두께 r픽셀)를 그린다. 맞닿은 경계는 번호가 큰 쪽에만 그려 두 겹이 되지 않게 한다.
    경계의 위치는 항상 전체 라벨로 정하므로, 다른 구조를 켜고 꺼도 선이 움직이지 않는다."""
    h, w = labels.shape
    padded = np.pad(labels, r)
    chosen = np.isin(padded, values)
    lowest = labels.copy()                 # 주변 r픽셀 안에서 가장 작은 라벨 번호
    near = np.zeros((h, w), bool)          # 주변 r픽셀 안에 고른 구조가 있는지
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            lowest = np.minimum(lowest, padded[dy:dy + h, dx:dx + w])
            near |= chosen[dy:dy + h, dx:dx + w]
    out = rgb.copy()
    out[(labels > lowest) & near] = color
    return out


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


# ───────────────────────── 전체 비교 화면 ─────────────────────────
STYLE = """<style>
.block-container{padding:3.2rem 2.5rem 1rem}
.block-container table{width:100%;word-break:keep-all}
.lv-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;margin-bottom:12px}
.lv-head b{font-size:1.6rem}.lv-head .legend{margin-left:auto}
.lv-strip{display:grid;grid-template-columns:repeat(5,1fr);background:#000;color:#fff;border-radius:8px;overflow:hidden;margin-bottom:2rem}
.lv-strip>div+div{border-left:1px solid #3a3d47}.lv-strip img{width:100%;display:block}
.lv-cap{display:flex;justify-content:space-between;gap:8px;padding:8px 12px;background:#181a21;font-size:.9rem}
.lv-none{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;padding:8px;color:#b4b8c4;text-align:center}
.lv-none small{overflow-wrap:anywhere}
</style>"""


def data_uri(rgb):
    buffer = BytesIO()
    same_size(rgb).save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def paint(labels):
    """체크한 구조만 라벨 색으로 칠한다."""
    image = base
    for value, _, color in shown:
        image = fill(image, labels == value, color, alpha)
    return image


def draw_prediction(pred):
    """예측(채움) → 정답(윤곽선) → 예측 좌심실의 장축(체크했을 때) 순서로 겹쳐 그린다.
    색은 모델이 예측한 구조만 칠한다. 4클래스 모델이면 심근과 좌심방도 칠해진다."""
    values = [value for value, _, _ in shown]
    image = outline(paint(pred), gt_labels, values, GT_LINE, r + 1)
    return draw_axis(image, pred == 1, (sx, sy), r, alpha) if show_axis else image


def legend():
    chip = "<i style='display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 6px 0 14px;{}'></i>{}"
    items = [chip.format(f"background:rgb{color}", name) for _, name, color in shown]
    if shown:
        items.append(chip.format("border:2px solid #888;background:#fff", "정답 윤곽"))
    if show_axis:
        items.append(chip.format("background:#ffe100", "예측 장축"))
    return "".join(items)


def lv_only_note(opened):
    """좌심실만 학습한 모델이 있으면 알려 준다."""
    names = [spec["name"] for spec, meta, _ in opened if meta and meta["classes"] < 4]
    return f" ({', '.join(names)}: 좌심실만 학습)" if names else ""


def show_comparison(opened, img_gt, patient, view, phase, quality, official):
    """위: 모델별 예측을 이어 붙인 한 줄, 아래: 원본, 정답, 비교 표."""
    w, h = VIEW_SIZE
    truth = compute_ef(patient)
    cells = ""
    rows = f"| **정답 (GT)** | — | — | — | {truth['ef']:.1f}% | {ef_badge(truth['ef'])} | 기준 |\n" if truth else ""
    for spec, meta, reason in opened:
        name, score, line = html.escape(spec["name"]), "—", "— | — | — | — | — | —"
        if meta is None:
            body = (f"<div class='lv-none' style='aspect-ratio:{w}/{h}'>예측 결과 자리"
                    f"<small>{html.escape(reason)}</small></div>")
        else:
            pred = predict_frame(meta["source"], patient, view, phase)
            scores = [f"{x[0]:.3f}" if x else "—" for x in label_scores(pred, meta["classes"])]
            ef = compute_ef(patient, meta["source"])
            value = f"{ef['ef']:.1f}% | {ef_badge(ef['ef'])}" if ef else "— | —"
            gap = f"{ef['ef'] - truth['ef']:+.1f}%p" if ef and truth else "—"
            score, line = scores[0], f"{' | '.join(scores)} | {value} | {gap}"
            body = f"<img alt='{name} 예측과 정답 윤곽' src='{data_uri(draw_prediction(pred))}'>"
        cells += f"<div><div class='lv-cap'><b>{name}</b><span>Dice {score}</span></div>{body}</div>"
        rows += f"| {name} | {line} |\n"

    st.markdown(STYLE + "<div class='lv-head'><b>LV Segmentation Demo</b>"
                f"<span>{patient} · {view} · {phase} | {ALL} | 화질 {html.escape(quality or '정보 없음')}</span>"
                f"<span class='legend'>{legend()}</span></div>"
                f"<div class='lv-strip'>{cells}</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 2.6])
    for column, title, image in ((c1, "원본", base), (c2, "정답 (GT)", img_gt)):
        column.markdown(f"**{title}**")
        show_image(column, image, None)
    c3.markdown(f"**모델 비교** (구조별 값은 Dice)\n\n| 모델 | 좌심실 | 심근 | 좌심방 | 박출률 | 구간 | 정답과 차이 |\n"
                f"|:--|--:|--:|--:|--:|:--|--:|\n{rows}")
    c3.caption("정답과 차이 = 모델 마스크로 구한 박출률 − 정답 마스크로 구한 박출률. 0에 가까울수록 정확합니다."
               + ("" if official is None else f" (참고: CAMUS 공식 박출률 {official:.0f}%)"))
    st.caption("Dice는 지금 보는 영상 한 장 기준(그림 위 값은 좌심실), 박출률은 2CH·4CH의 ED·ES 네 장으로 구합니다. "
               "교육용 프로젝트이며 의료 진단에 사용할 수 없습니다." + lv_only_note(opened))


# ───────────────────────── 사이드바 ─────────────────────────
st.sidebar.header("설정")

if not (DATA / "database_nifti").is_dir():
    st.error(f"데이터 폴더를 찾지 못했습니다: {DATA / 'database_nifti'}")
    st.stop()

choice = st.sidebar.selectbox("모델", [spec["name"] for spec in MODELS] + [ALL])
opened = [(spec, *open_model(spec)) for spec in MODELS if choice in (ALL, spec["name"])]
patients = [f"patient{i:04d}" for i in PATIENT_IDS]
patient = st.sidebar.selectbox("환자 번호", patients, format_func=lambda p: p.replace("patient", ""))
view = st.sidebar.radio("단면", ["4CH", "2CH"], horizontal=True)
phase = st.sidebar.radio("시점", ["ED", "ES"], horizontal=True)
st.sidebar.markdown("표시할 구조")
shown = [label for label in LABELS if st.sidebar.checkbox(label[1], value=True)]
show_axis = st.sidebar.checkbox("예측 장축 표시", value=True)
alpha = st.sidebar.slider("마스크 투명도", 0.1, 0.9, 0.45, 0.05)

# ───────────────────────── 본문 ─────────────────────────
if choice != ALL:
    spec, meta, reason = opened[0]
    st.title("LV Segmentation Demo")
    if meta is None:
        st.error(f"{choice} 모델을 열 수 없습니다. {reason}")
        st.stop()
    st.caption(f"{patient} · {view} · {phase}   |   모델 {choice} "
               f"({meta['arch']}, {meta['classes']}클래스, 입력 {meta['size']}, epoch {meta['epoch']}, split={meta['split']})")

trained = [spec["name"] for spec, meta, _ in opened
           if meta and patient in training_patients(meta["split"])]
if trained:
    st.warning(f"이 환자는 학습에 사용되었습니다 ({', '.join(trained)}). 점수가 실제보다 높게 나올 수 있습니다.")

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
img_gt = paint(gt_labels)
info = DATA / "database_nifti" / patient / f"Info_{view}.cfg"
quality = read_info(info, "ImageQuality")

if choice == ALL:
    official = read_info(info, "EF")
    show_comparison(opened, img_gt, patient, view, phase, quality,
                    float(official) if official else None)
    st.stop()

pred = predict_frame(meta["source"], patient, view, phase)
badge_color = QUALITY_COLOR.get((quality or "").lower(), "gray")
st.markdown(f":{badge_color}-badge[화질 {quality or '정보 없음'}]")

c1, c2, c3 = st.columns(3)
show_image(c1, img_original, "원본")
show_image(c2, img_gt, "원본 + 정답 마스크")
show_image(c3, draw_prediction(pred), "원본 + 정답 + 예측 마스크")
st.markdown(legend(), unsafe_allow_html=True)
if lv_only_note(opened):
    st.caption(lv_only_note(opened))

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