import torch
from torch.nn import functional as F
import streamlit as st
from .core import GROUPS,SEEDS,RUNS,load,measure

RESULTS = RUNS/'reproduced'/'E6'
if not (RESULTS/'testing'/'scores.csv').exists():
    RESULTS = RUNS/'ensemble_final'

@st.cache_resource
def networks():
    return [load(t,seed) for t in GROUPS['E6'] for seed in SEEDS]

@torch.inference_mode()
def infer(frames):
    x=torch.cat([F.interpolate(torch.from_numpy(im)[None,None],(384,384),mode='bilinear',align_corners=False,antialias=True) for im in frames]).cuda()
    x=x-x.amin((2,3),keepdim=True)
    x=x/x.amax((2,3),keepdim=True).clamp_min(1.e-8)
    y=sum(m(x).softmax(1) for m in networks())/10
    return [F.interpolate(y[j:j+1],im.shape,mode='bilinear',align_corners=False)[0].argmax(0).byte().cpu().numpy() for j,im in enumerate(frames)]


def compute(labels,spacing):
    result=measure({f'{v}_{t}':(mask,spacing[v,t]) for (v,t),mask in labels.items()})
    return result if result['status']=='ok' else None
