from pathlib import Path
import torch
import numpy as np
import SimpleITK as sitk
from torch.nn import functional as F
from models import cfg
from datasets import CamusDataset
from .architectures import build
from simpson import biplane_ef

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / cfg['root']
RUNS = ROOT / 'runs'
SEEDS = (0,42,123,1234,2024)
MODELS = tuple(f'C{i}' for i in range(6))
GROUPS = {'E6': ('C2','C3'), 'E20': ('C1','C2','C3','C4')}

def dataset(split):
    return CamusDataset(DATA, split, partition='official', classes=4,
                        image_size=384, mask_mode='nearest-exact')

def check_split():
    ids = [dataset(s).patients for s in ('training','validation','testing')]
    if [len(x) for x in ids] != [400,50,50] or len(set(sum(ids,[]))) != 500:
        raise ValueError('Expected 400/50/50 distinct patients in the official split')

def load(tag,seed):
    key=Path(tag)/str(seed)/'best.pth'
    path=RUNS/'c_final'/key
    if not path.is_file():
        path=RUNS/'ensemble_team'/'weights'/key
    ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    expected={'classes':4,'experiment':tag,'image_size':384,'split':'official','mask_mode':'nearest-exact'}
    if any(ck.get(k)!=v for k,v in expected.items()) or ck.get('seed',seed)!=seed:
        raise ValueError(f'Wrong checkpoint metadata: {path}')
    model=build(tag,False)
    model.load_state_dict(ck['state_dict'])
    return model.eval().cuda()

def gt_frame(ds,i):
    pat,v,t=ds.samples[i]
    im=sitk.ReadImage(str(ds.directory/pat/f'{pat}_{v}_{t}_gt.nii.gz'))
    return sitk.GetArrayFromImage(im).squeeze().astype(np.uint8),im.GetSpacing()[:2]

def measure(labels):
    def read(view,phase):
        mask,spacing=labels[f'{view}_{phase}']
        return mask==1,spacing
    try:
        with np.errstate(all='raise'):
            res=biplane_ef(read)
        if res['edv']>0 and np.isfinite(list(res.values())).all():
            return {**res,'status':'ok' if res['esv']<=res['edv'] else 'ESV>EDV'}
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError):
        pass
    return dict(edv=np.nan,esv=np.nan,ef=np.nan,status='invalid')

def reference(pat):
    values=[]
    for v in ('2CH','4CH'):
        path=DATA/'database_nifti'/pat/f'Info_{v}.cfg'
        values.append(float(next(l.split(':')[1] for l in path.read_text().splitlines() if l.startswith('EF:'))))
    if values[0]!=values[1]:raise ValueError('Reference EF mismatch')
    return values[0]
