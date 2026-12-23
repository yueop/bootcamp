"""Frozen E6 evaluation on the MedOtter CardiacUDC annotated release."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import pyarrow
import pyarrow.parquet as pq
import torch
from .core import ROOT, RUNS, GROUPS, SEEDS
from .e6 import infer

REV = '62dc032ee1fc1b319d726ef485700d13773c15e7'
URL = f'https://huggingface.co/datasets/MedOtter/CardiacUDC/resolve/{REV}/annotated/train-00000-of-00001.parquet'
SHA = 'c286113c007fe869d15033255d86d0d38c61b4825ec8f463237eb5169f5499d7'
DATA = ROOT/'data/external/cardiac.parquet'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def decode(obj):
    return cv2.imdecode(np.frombuffer(obj['bytes'],np.uint8),cv2.IMREAD_UNCHANGED)


def score(rec, gt, pred):
    assert gt.shape == pred.shape == (rec['height'],rec['width'])
    assert rec['view']=='A4C' and rec['has_mask'] and gt.max()<=4
    row = {k:rec[k] for k in ('site','group_id','video_id','frame_index','label_remapped','video_truncated')}
    row['source'] = 'filled' if rec['mask_filled_from_contour'] else 'native'
    row['all4'] = all((gt==k).any() for k in (1,2,3,4))
    for cls,src,dst in [('LV',1,1),('LA',2,3)]:
        a,b = gt==src,pred==dst
        n,m = int(a.sum()),int(b.sum())
        row[cls+'_gt'],row[cls+'_pred'] = n,m
        row[cls] = 2*int((a & b).sum())/(n+m) if n else None
    row['pair'] = (row['LV']+row['LA'])/2 if None not in (row['LV'],row['LA']) else None
    return row


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows,subset,cls):
    sample = [r for r in rows if r[cls] is not None]
    values = np.array([r[cls] for r in sample])
    groups,g = np.unique([r['group_id'] for r in sample],return_inverse=True)
    cnt,total = np.bincount(g),np.bincount(g,weights=values)
    ids = np.random.default_rng(42).integers(len(groups),size=(10000,len(groups)))
    lo,hi = np.percentile(total[ids].sum(1)/cnt[ids].sum(1),[2.5,97.5])
    return dict(subset=subset,metric=cls,frames=len(sample),groups=len(groups),
                videos=len(set(r['video_id'] for r in sample)),mean=values.mean(),
                sd=values.std(ddof=1),median=np.median(values),ci_low=lo,ci_high=hi,
                group_mean=(total/cnt).mean(),zeros=int((values==0).sum()))


def run(out):
    assert sha(DATA)==SHA
    out.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'repro/e6.py',ROOT/'repro/architectures.py',ROOT/'repro/core.py']
    for tag in GROUPS['E6']:
        for seed in SEEDS:
            key=Path(tag)/str(seed)/'best.pth'
            path=RUNS/'c_final'/key
            paths.append(path if path.is_file() else RUNS/'ensemble_team/weights'/key)
    info=dict(url=URL,model='E6',seeds=SEEDS,pyarrow=pyarrow.__version__,
              torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,
              sha256={str(p.relative_to(ROOT)):sha(p) for p in paths+[DATA]})
    (out/'manifest.json').write_text(json.dumps(info,indent=2))
    rows=[]
    for batch in pq.ParquetFile(DATA).iter_batches(batch_size=4):
        recs=batch.to_pylist()
        images=[decode(r['image']).astype(np.float32) for r in recs]
        assert all(x.ndim==2 for x in images)
        for r,p in zip(recs,infer(images),strict=True):
            rows.append(score(r,decode(r['mask']),p))
        if len(rows)%200==0:
            print(len(rows),flush=True)
    assert len(set((r['video_id'],r['frame_index']) for r in rows))==len(rows)==2257
    write(out/'frames.csv',rows)
    native=[r for r in rows if r['source']=='native']
    assert len(native)==1709
    subsets={'native':native,'filled':[r for r in rows if r['source']=='filled'],
             'native_all4':[r for r in native if r['all4']],
             'native_intact':[r for r in native if not r['video_truncated']],
             'native_G':[r for r in native if r['site']=='G'],
             'native_R':[r for r in native if r['site']=='R']}
    stats=[summary(v,k,c) for k,v in subsets.items() for c in ('LV','LA','pair')]
    write(out/'scores.csv',stats)
    print(stats[0])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=RUNS/'external_e6/cardiac')
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    if args.download and not DATA.exists():
        import requests
        r=requests.get(URL,timeout=120)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=SHA:
            raise ValueError('Unexpected dataset version')
        DATA.parent.mkdir(parents=True,exist_ok=True)
        with DATA.open('xb') as f:
            f.write(r.content)
    run(args.out)
