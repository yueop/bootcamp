# Adapted from team app2.py (53f066c)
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

st.title("심장 초음파 분석")
st.caption("CAMUS · E6 앙상블 · 교육용 시연  /  의료 진단용이 아닙니다.")
patients=sorted((DATA/'database_split/subgroup_testing.txt').read_text().split())
patient=st.sidebar.selectbox('환자',patients,index=patients.index('patient0241'))
mode=st.sidebar.radio('분할 방식',['저장된 E6 예측','E6 실시간 추론'])
live=mode.startswith('E6')
view=st.sidebar.radio('단면',['4CH','2CH'],horizontal=True)
phase=st.sidebar.radio('시점',['ED','ES'],horizontal=True)
shown=[label for label in LABELS if st.sidebar.checkbox(label[1],value=True)]
show_axis=st.sidebar.checkbox('예측 장축 표시',value=True)
gt_alpha=pred_alpha=st.sidebar.slider('마스크 투명도',0.,1.,.45,.05)
st.sidebar.caption('실시간 모드는 환자별 최초 선택 시 추론하고 세션 중 결과를 재사용합니다.')
try:
    images,truth,predictions,spacing=study(patient,live)
except Exception as e:
    st.error(f"입력 또는 모델을 확인하세요 ({type(e).__name__}). 저장된 E6 예측으로 전환할 수 있습니다.")
    st.stop()
key=(view,phase)
frame,gt_labels,pred=images[key],truth[key],predictions[key]
sx,sy=spacing[key]
r=max(2,min(frame.shape)//200)
base=to_rgb(frame)
grades={v:read_info(DATA/'database_nifti'/patient/f'Info_{v}.cfg','ImageQuality') or '미상' for v in ('2CH','4CH')}
st.caption(f"{patient}  ·  {mode}  ·  {view} {phase}  ·  화질 {grades[view]}")
cols=st.columns(3)
show_image(cols[0],base,'원본')
show_image(cols[1],paint(gt_labels,gt_alpha),'전문가 정답')
show_image(cols[2],draw_prediction(pred),'E6 예측')
st.markdown(legend(),unsafe_allow_html=True)
st.caption('현재 프레임 Dice　'+'　·　'.join(f'{n} {dice_iou(gt_labels==i,pred==i)[0]*100:.2f}%' for i,n,_ in LABELS))
st.subheader('좌심실 박출률')
st.caption('2CH와 4CH의 ED·ES 네 장으로 계산합니다. 화면에서 선택한 한 장의 측정값과 구분하세요.')
values=measure(predictions,spacing)
ref=measure(truth,spacing)
if values:
    for col,k,n,u in zip(st.columns(3),['edv','esv','ef'],['이완기 말 용적','수축기 말 용적','추정 박출률'],['mL','mL','%']):
        col.metric(n,f'{values[k]:.1f} {u}')
    if ref:st.caption(f"전문가 마스크에서 같은 방식으로 계산한 EF {ref['ef']:.1f}%　·　절대 차이 {abs(ref['ef']-values['ef']):.1f}%p")
show_report(values,(patient,mode),any(v.lower()=='poor' for v in grades.values()))
