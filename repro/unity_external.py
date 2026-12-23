"""Frozen CAMUS E6 evaluation on Unity 2020-12-05 labels-ival, A2C/A4C."""
import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import scipy
import torch
from scipy.interpolate import CubicSpline
from .core import ROOT, RUNS, GROUPS, SEEDS

DATA = ROOT / "data/unity"
BASE = "https://data.unityimaging.net/files/"
FILES = ("2020-12-05/labels.zip", "additional/view_index_20220705.csv",
         "2020-12-05/png-cache.zip")
VIEWS = ("a2c", "a4c")


def download():
    import requests
    DATA.mkdir(parents=True, exist_ok=True)
    for item in FILES:
        path = DATA / Path(item).name
        if path.exists():
            continue
        with requests.get(BASE+item, stream=True, timeout=120,
                          headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            tmp = path.with_suffix(".download")
            with tmp.open("xb") as f:
                for block in r.iter_content(1024*1024):
                    f.write(block)
            if "Content-Length" in r.headers and tmp.stat().st_size != int(r.headers["Content-Length"]):
                raise IOError(tmp)
            tmp.rename(path)


def cohort():
    with zipfile.ZipFile(DATA/"labels.zip") as z:
        labels = json.loads(z.read("labels/labels-ival.json"))
    with (DATA/"view_index_20220705.csv").open() as f:
        rows = list(csv.DictReader(f))
    views = {}
    for r in rows:
        if r["file"] in views and views[r["file"]] != r["view"]:
            raise ValueError("Conflicting view labels")
        views[r["file"]] = r["view"]
    selected = []
    for name, obj in sorted(labels.items()):
        if views.get(name) in VIEWS and obj["labels"]["curve-lv-endo"]["type"] == "curve":
            selected.append((name, views[name], obj["labels"]))
    assert len(labels) == 1090
    assert Counter(v for _,v,_ in selected) == {"a2c":167, "a4c":238}
    return selected


def points(label):
    xy = np.column_stack([np.fromstring(label[k],sep=" ") for k in ("x","y")])
    xy = xy[np.r_[True, np.any(np.diff(xy,axis=0)!=0,axis=1)]]
    if len(xy)<3 or not np.isfinite(xy).all():
        raise ValueError("Degenerate contour")
    return xy


def spline(xy):
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    return CubicSpline(t,xy,axis=0,bc_type="natural")(np.linspace(0,t[-1],512))


def fill(poly, shape):
    dst = np.zeros(shape,np.uint8)
    cv2.fillPoly(dst,[np.rint(poly*16).astype(np.int32)],1,shift=4)
    if not dst.any():
        raise ValueError("Empty reference")
    return dst.astype(bool)


def reference(labels,shape):
    # Close the LV and LA at the base. Join corresponding ends for myocardium.
    xy = points(labels["curve-lv-endo"])
    endo = spline(xy)
    gt = {"LV":fill(endo,shape), "LV_linear":fill(xy,shape)}
    if labels["curve-la-endo"]["type"] == "curve" and len(labels["curve-la-endo"]["x"].split()) >= 3:
        gt["LA"] = fill(spline(points(labels["curve-la-endo"])),shape)
    if labels["curve-lv-epi"]["type"] == "curve":
        epi = spline(points(labels["curve-lv-epi"]))
        ends = endo[[0,-1]]
        if np.linalg.norm(ends-epi[[0,-1]]) < np.linalg.norm(ends-epi[[-1,0]]):
            epi = epi[::-1]
        gt["MYO"] = fill(np.vstack([endo,epi]),shape) & ~gt["LV"]
    return gt


def dice(a,b):
    return 2*int((a & b).sum())/(int(a.sum())+int(b.sum()))


def score(name,view,labels,pred):
    gt = reference(labels,pred.shape)
    r = dict(file=name,view=view,video=name.rsplit("-",1)[0],
             height=pred.shape[0],width=pred.shape[1],
             gt_pixels=int(gt["LV"].sum()),pred_pixels=int((pred==1).sum()))
    for key,k in (("LV",1),("LV_linear",1),("MYO",2),("LA",3)):
        r[key] = dice(pred==k,gt[key]) if key in gt else None
    r["macro"] = None
    if "LA" in gt and "MYO" in gt:
        r["macro"] = float(np.mean([r[k] for k in ("LV","MYO","LA")]))
    return r


def summarize(rows,key,view):
    by_video = defaultdict(list)
    for r in rows:
        if (view=="all" or view==r["view"]) and r[key] is not None:
            by_video[r["video"]].append(r[key])
    scores = np.array([d for vals in by_video.values() for d in vals])
    sums = np.array([sum(vals) for vals in by_video.values()])
    sizes = np.array([len(vals) for vals in by_video.values()])
    idx = np.random.default_rng(42).integers(len(sums),size=(10000,len(sums)))
    boot = sums[idx].sum(1)/sizes[idx].sum(1)
    lo,hi = np.percentile(boot,[2.5,97.5])
    return dict(view=view,metric=key,frames=len(scores),videos=len(sums),
                mean=scores.mean(),sd=scores.std(ddof=1),median=np.median(scores),
                p10=np.percentile(scores,10),ci_low=lo,ci_high=hi,
                video_mean=(sums/sizes).mean(),zeros=int((scores==0).sum()))


def write(path,rows):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def run(out):
    from .e6 import infer
    selection = cohort()
    out.mkdir(parents=True,exist_ok=False)
    sources = [DATA/Path(s).name for s in FILES]
    for tag in GROUPS["E6"]:
        for seed in SEEDS:
            rel = Path(tag)/str(seed)/"best.pth"
            ck = RUNS/"c_final"/rel
            sources.append(ck if ck.is_file() else RUNS/"ensemble_team/weights"/rel)
    sources += [Path(__file__),ROOT/"repro/e6.py",ROOT/"repro/core.py",ROOT/"repro/architectures.py"]
    manifest = {"model":"E6", "seeds":SEEDS, "models":GROUPS["E6"],
                "sources":[BASE+p for p in FILES],"primary":"LV, labels-ival A2C and A4C",
                "torch":torch.__version__, "numpy":np.__version__, "opencv":cv2.__version__,
                "scipy":scipy.__version__, "gpu":torch.cuda.get_device_name(),
                "sha256":{str(p.relative_to(ROOT)):sha(p) for p in sources}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows = []
    with zipfile.ZipFile(DATA/"png-cache.zip") as images:
        files = {}
        for entry in images.namelist():
            if entry.startswith("png-cache/01/") and entry.endswith(".png"):
                base = Path(entry).name
                name = base if base.startswith("01-") else "01-"+base
                assert name not in files
                files[name] = entry
        missing = [n for n,_,_ in selection if n not in files]
        assert not missing, (len(missing),missing[:1])
        print("Matched",len(selection),flush=True)
        for i in range(0,len(selection),4):
            batch = selection[i:i+4]
            frames = []
            for name,view,labels in batch:
                frame = cv2.imdecode(np.frombuffer(images.read(files[name]),np.uint8),cv2.IMREAD_GRAYSCALE)
                assert frame is not None and frame.max()>frame.min()
                frames.append(frame.astype(np.float32))
            preds = infer(frames)
            for (name,view,labels),pred,frame in zip(batch,preds,frames,strict=True):
                assert pred.shape == frame.shape
                r = score(name,view,labels,pred)
                xy = points(labels["curve-lv-endo"])
                r["outside"] = int((xy<0).any() or (xy>=np.array(pred.shape[::-1])).any())
                rows.append(r)
            if i%40==0:
                print(len(rows),"/",len(selection),flush=True)
    assert len(rows)==405
    write(out/"frames.csv", rows)
    stats = [summarize(rows,k,v) for k in ("LV","MYO","LA","macro","LV_linear")
             for v in ("all",*VIEWS)]
    write(out/"scores.csv",stats)
    print(stats[0])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=RUNS/"unity_e6"/"evaluation")
    args = parser.parse_args()
    if args.download:
        download()
    run(args.out)
