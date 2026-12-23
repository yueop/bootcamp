# Adapted from team app2.py (7422232)
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from repro.core import DATA
from repro.report_generator import show_report
from repro.e6 import RESULTS,compute as measure,infer
import numpy as np
import streamlit as st
import SimpleITK as sitk
from PIL import Image,ImageOps
from axis_mask import draw_axis
VIEW_SIZE = (640, 528)  # 화면에 보여 줄 사진 크기 (가로, 세로), 모든 환자 공통

# (라벨 번호, 이름, 색) 정답과 예측에 같은 색을 쓴다
LABELS = [(1, "좌심실", (27, 220, 190)), (2, "심근", (255, 170, 60)), (3, "좌심방", (235, 105, 180))]

st.set_page_config(page_title="LV Segmentation Demo", layout="wide")


# ───────────────────────── 데이터 / 모델 ─────────────────────────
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


def same_size(rgb):
    """비율을 유지한 채 모든 사진을 VIEW_SIZE로 맞춘다. 남는 곳은 검은색."""
    return ImageOps.pad(Image.fromarray(rgb), VIEW_SIZE, color=(0, 0, 0))


def show_image(col, image, caption):
    image = same_size(image)
    try:
        col.image(image, caption=caption, width="stretch")
    except Exception:                      # 구버전 Streamlit
        col.image(image, caption=caption, use_container_width=True)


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


@st.cache_data(show_spinner="네 프레임의 분할 결과를 준비하고 있습니다.")
def study(p,live):
    keys=[(v,t) for v in ['2CH','4CH'] for t in ['ED','ES']]
    imgs,gt,spacing,preds={},{},{},{}
    for k in keys:
        v,t=k
        imgs[k],spacing[k]=read_nifti(frame_path(p,v,t))
        gt[k]=read_nifti(frame_path(p,v,t,'_gt'))[0].astype(int)
        if not live:
            with np.load(RESULTS/'testing'/f'{p}_{v}_{t}.npz') as a:
                preds[k]=a['mask']
    if live:preds=dict(zip(keys,infer(list(imgs.values()))))
    for k in keys:
        if imgs[k].shape!=preds[k].shape:raise ValueError('shape')
    return imgs,gt,preds,spacing

def ef_band(ef):
    """팀 앱의 구간을 화면에 표시된 값 기준으로 구분한다."""
    displayed = round(ef, 1)
    if displayed >= 50:
        return "50% 이상", "green"
    if displayed >= 40:
        return "40% 이상 50% 미만", "orange"
    return "40% 미만", "red"


def show_frame_scores(gt, prediction, pixel_area):
    rows = []
    for value, name, _ in LABELS:
        actual, estimated = gt == value, prediction == value
        dice, iou = dice_iou(actual, estimated)
        rows.append({
            "구조": name,
            "Dice": f"{dice:.2%}",
            "IoU": f"{iou:.2%}",
            "정답 면적 (cm²)": f"{actual.sum() * pixel_area:.2f}",
            "예측 면적 (cm²)": f"{estimated.sum() * pixel_area:.2f}",
        })
    st.table(rows, hide_index=True)


def show_measurements(ref, values, recorded):
    st.subheader("좌심실 박출률")
    st.caption("2CH와 4CH의 ED·ES 네 장으로 계산합니다. 전문가 마스크와 E6 예측에 같은 Simpson 방식을 적용합니다.")
    for col, title, result in zip(st.columns(2), ["전문가 마스크 EF", "E6 예측 EF"], [ref, values]):
        col.metric(title, f"{result['ef']:.1f} %" if result else "—")
        if result:
            band, color = ef_band(result["ef"])
            col.badge(band, color=color)
    if not (ref and values):
        st.warning("용적 또는 박출률을 비교할 수 없습니다. 네 영상과 좌심실 경계를 확인하세요.")
    rows = []
    for key, title, unit in [("edv", "이완기 말 용적", "mL"), ("esv", "수축기 말 용적", "mL"), ("ef", "박출률", "%")]:
        diff_unit = "%p" if key == "ef" else unit
        rows.append({
            "측정 항목": title,
            "전문가 마스크": f"{ref[key]:.1f} {unit}" if ref else "—",
            "E6 예측": f"{values[key]:.1f} {unit}" if values else "—",
            "절대 차이": f"{abs(values[key]-ref[key]):.1f} {diff_unit}" if ref and values else "—",
        })
    st.table(rows, hide_index=True)
    if recorded is not None:
        delta = f" · E6와 기록값의 절대 차이 {abs(recorded-values['ef']):.1f}%p" if values else ""
        st.caption(f"CAMUS 기록 EF {recorded:.1f}%{delta}  |  위 표의 차이는 두 마스크에서 계산한 값 기준입니다.")


st.title("심장 초음파 분석")
st.caption("CAMUS 공식 테스트 · E6 앙상블 · 교육용 시연 / 의료 진단용이 아닙니다.")
split_dir = DATA / "database_split"
patients = sorted((split_dir / "subgroup_testing.txt").read_text().split())
training = set((split_dir / "subgroup_training.txt").read_text().split())
if not patients:
    st.error("공식 테스트 목록이 비어 있습니다.")
    st.stop()

st.sidebar.header("영상 선택")
patient = st.sidebar.selectbox("환자", patients, index=patients.index("patient0241") if "patient0241" in patients else 0)
if patient in training:
    st.warning("이 환자는 학습 목록에도 포함되어 있습니다. 독립 테스트 점수로 사용하지 마세요.")
mode = st.sidebar.radio("분할 방식", ["저장된 E6 예측", "E6 실시간 추론"])
live = mode.startswith("E6")
view = st.sidebar.radio("단면", ["4CH", "2CH"], horizontal=True)
phase = st.sidebar.radio("시점", ["ED", "ES"], horizontal=True)
st.sidebar.subheader("표시 설정")
shown = [label for label in LABELS if st.sidebar.checkbox(label[1], value=True)]
show_axis = st.sidebar.checkbox("예측 장축 표시", value=True)
gt_alpha = st.sidebar.slider("정답 마스크 투명도", 0., 1., .45, .05)
pred_alpha = st.sidebar.slider("예측 마스크 투명도", 0., 1., .45, .05)
st.sidebar.caption("실시간 모드는 환자별 최초 추론 후 결과를 재사용합니다. 표시 설정은 측정값에 영향을 주지 않습니다.")

try:
    images, truth, predictions, spacing = study(patient, live)
except Exception as exc:
    st.error(f"영상 또는 모델을 확인하세요 ({type(exc).__name__}). 다른 분할 방식으로 전환해 보세요.")
    st.stop()

key = (view, phase)
frame, gt_labels, pred = images[key], truth[key], predictions[key]
sx, sy = spacing[key]
r = max(2, min(frame.shape) // 200)
base = to_rgb(frame)
info = {v: DATA / "database_nifti" / patient / f"Info_{v}.cfg" for v in ("2CH", "4CH")}
grades = {v: read_info(path, "ImageQuality") or "미상" for v, path in info.items()}
grade = grades[view]
color = QUALITY_COLOR.get(grade.lower(), "gray")
st.markdown(f"**{patient}**　 ·　 {mode}　 ·　 **{view} {phase}**　 :{color}-badge[화질 {grade}]")
cols = st.columns(3)
show_image(cols[0], base, "원본")
show_image(cols[1], paint(gt_labels, gt_alpha), "전문가 정답")
show_image(cols[2], draw_prediction(pred), "E6 예측")
if shown or show_axis:
    st.markdown(legend(), unsafe_allow_html=True)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("구조별 분할 성능")
    st.caption(f"선택한 {view} {phase} 한 장의 결과입니다. 면적은 원본 픽셀 간격을 반영했습니다.")
    show_frame_scores(gt_labels, pred, sx * sy / 100)
    st.caption("Dice와 IoU는 정답과 예측이 겹치는 정도입니다. 100%에 가까울수록 잘 일치합니다.")
values = measure(predictions, spacing)
ref = measure(truth, spacing)
try:
    efs = [float(read_info(path, "EF")) for path in info.values()]
    recorded = efs[0] if efs[0] == efs[1] and 0 <= efs[0] <= 100 else None
except (TypeError, ValueError):
    recorded = None
with right:
    show_measurements(ref, values, recorded)
show_report(values, (patient, mode), any(v.lower() == "poor" for v in grades.values()))
