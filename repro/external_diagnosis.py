"""From repository root: python -m repro.external_diagnosis"""
from pathlib import Path
from collections import defaultdict
import csv, zipfile, json, sys
import cv2
import numpy as np
import SimpleITK as sitk
import pyarrow.parquet as pq
from .unity_external import cohort,reference
from .core import ROOT,RUNS,DATA
from .e6 import infer

out=RUNS/'external_e6'/'diagnosis'
out.mkdir(exist_ok=True)
def read(f):
    with f.open() as stream:
        return list(csv.DictReader(stream))

def write(f, rows):
    with (out/f).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def cases():
    folder=RUNS/'ensemble_final/testing'
    for r in read(folder/'E6.csv'):
        if not r['frame'].startswith('4CH'):continue
        p=r['patient']
        name=p+'_'+r['frame']
        def load(s):
            return sitk.GetArrayFromImage(sitk.ReadImage(str(DATA/'database_nifti'/p/(name+s+'.nii.gz')))).squeeze()
        img=load('')
        gt=load('_gt')==1
        pred=np.load(folder/(name+'.npz'))['mask']==1
        yield 'CAMUS',name,p,r['frame'][-2:],img,gt,int(pred.sum()),float(r['LV'])
    data={r['file']:r for r in read(RUNS/'unity_e6/evaluation/frames.csv')}
    with zipfile.ZipFile(ROOT/'data/unity/png-cache.zip') as z:
        paths={Path(f).name:f for f in z.namelist() if f.endswith('.png')}
        for f,v,l in cohort():
            if v!='a4c':continue
            r=data[f]
            img=cv2.imdecode(np.frombuffer(z.read(paths[f]),np.uint8),0)
            gt=reference(l,img.shape)['LV']
            assert gt.sum()==int(r['gt_pixels'])
            yield 'Unity',f,r['video'],'-',img,gt,int(r['pred_pixels']),float(r['LV'])
    data={(r['video_id'],int(r['frame_index'])):r for r in read(RUNS/'external_e6/cardiac/frames.csv') if r['source']=='native' and min(int(r[k+'_gt']) for k in ('LV','LA'))>=100}
    def decode(t):
        return cv2.imdecode(np.frombuffer(t['bytes'],np.uint8),-1)
    for batch in pq.ParquetFile(ROOT/'data/external/cardiac.parquet').iter_batches(batch_size=32):
        for t in batch.to_pylist():
            key=t['video_id'],t['frame_index']
            if key not in data:continue
            r=data[key]
            img=decode(t['image'])
            gt=decode(t['mask'])==1
            assert gt.sum()==int(r['LV_gt'])
            yield 'CardiacUDC',key[0]+'_'+str(key[1]),r['group_id'],r['site'],img,gt,int(r['LV_pred']),float(r['LV'])

def dice(a,b):
    return 2*(a&b).sum()/(a.sum()+b.sum())

def measure():
    rows=[]
    for db,name,g,site,im,gt,n,lv in cases():
        h,w=im.shape
        y,x=np.nonzero(gt)
        size=len(x)
        tp=lv*(n+size)/2
        rows.append(dict(db=db,name=name,group=g,site=site,h=h,w=w,aspect=w/h,dice=lv,
            pct=100*size/im.size,x=x.mean()/w,y=y.mean()/h,ratio=n/size,
            recall=tp/size,precision=tp/n if n else 0,black=(im<=5).mean(),input_width=(np.ptp(x)+1)*384/w))
    assert len(rows)==1749
    write('geometry.csv',rows)
    for k in ['CAMUS','Unity','CardiacUDC','G','R']:
        a=[r for r in rows if r['db']==k or r['site']==k]
        print(k,len(a),'mean,median,<.5',round(np.mean([r['dice'] for r in a]),3),round(np.median([r['dice'] for r in a]),3),sum(r['dice']<.5 for r in a))
        print({q:round(float(np.median([r[q] for r in a])),3) for q in ('aspect','pct','x','y','ratio','black','input_width')})
        print('by size',[(len(t),round(np.mean(t),3)) for lo,hi in [(0,3),(3,5),(5,10),(10,101)] if (t:=[r['dice'] for r in a if lo<=r['pct']<hi])])
if __name__=='__main__':measure()
