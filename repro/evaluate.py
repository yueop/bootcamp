"""Run predeclared E6/E20 or compare all 63 subsets on validation only."""
import argparse
import csv
import itertools
import json

import numpy as np
import torch
from torch.nn import functional as F

from .core import (GROUPS, MODELS, SEEDS, RUNS, check_split, dataset, gt_frame,
                   load, measure, reference)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def predict(ds, tags, search):
    if search:
        # Keep only the six seed averages on GPU for the subset search.
        x = torch.stack([ds[i][0] for i in range(len(ds))]).cuda()
        for_tag = {}
        for tag in tags:
            total = 0
            for seed in SEEDS:
                m = load(tag, seed)
                total = total + torch.cat([m(b).softmax(1) for b in x.split(4)])
                del m
            for_tag[tag] = total / len(SEEDS)
        for i in range(len(ds)):
            yield {tag: prob[i] for tag, prob in for_tag.items()}
    else:
        nets = [load(tag, seed) for tag in tags for seed in SEEDS]
        for i in range(0, len(ds), 4):
            x = torch.stack([ds[j][0] for j in range(i, i+4)]).cuda()
            yield from (sum(m(x).softmax(1) for m in nets) / len(nets))


def summarize(rows):
    a = np.array([[r[k] for k in ("LV","MYO","LA")] for r in rows])
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite Dice")
    return dict(n=len(rows), macro=a.mean(), LV=a[:,0].mean(),
                MYO=a[:,1].mean(), LA=a[:,2].mean())


@torch.inference_mode()
def evaluate(name, split, out):
    check_split()
    torch.set_num_threads(2)
    search = name == "search"
    if search and split != "validation":
        raise ValueError("Search is limited to the validation split")
    ds = dataset(split)
    tags = MODELS if search else GROUPS[name]
    groups = {"+".join(g): g for n in range(1,7)
              for g in itertools.combinations(tags,n)} if search else {name:tags}
    out.mkdir(parents=True, exist_ok=False)
    (out/"plan.json").write_text(json.dumps(dict(split=split, groups=groups, seeds=SEEDS), indent=2))
    rows = {k:[] for k in groups}
    patients = {k:[] for k in groups}
    for i, prob in enumerate(predict(ds,tags,search)):
        p,v,t = ds.samples[i]
        key = f"{v}_{t}"
        gt, spacing = gt_frame(ds,i)
        if i % 4 == 0:
            masks = {k:{} for k in groups}
            truth = {}
            ref = reference(p)
        truth[key] = gt, spacing
        if i % 4 == 3:
            gt_ef = measure(truth)["ef"]
        if search:
            merged = torch.stack([sum(prob[tag] for tag in g)/len(g) for g in groups.values()])
        else:
            merged = prob[None]
        target = torch.tensor(gt, device="cuda")
        for offset, chunk in enumerate(merged.split(12)):
            pred = F.interpolate(chunk, gt.shape, mode="bilinear", align_corners=False).argmax(1)
            scores = []
            for label in (1,2,3):
                a,b = pred==label, target==label
                scores.append(2*(a&b).sum((1,2)).double()/(a.sum((1,2))+b.sum()))
            scores = torch.stack(scores,1).cpu().tolist()
            for j, mask in enumerate(pred.byte().cpu().numpy()):
                tag = list(groups)[12*offset+j]
                lv,myo,la = scores[j]
                rows[tag].append(dict(patient=p,frame=key,LV=lv,MYO=myo,LA=la))
                masks[tag][key] = mask, spacing
                if not search:
                    np.savez_compressed(out/f"{p}_{key}.npz",mask=mask,spacing=spacing)
                if i % 4 == 3:
                    patients[tag].append(dict(patient=p,ref=ref,gt_ef=gt_ef,**measure(masks[tag])))
    final = []
    for tag,g in groups.items():
        rr = rows[tag]
        pp = patients[tag]
        assert len(rr)==200 and len(pp)==50
        write(out/f"{tag}.csv",rr)
        write(out/f"{tag}_ef.csv",pp)
        delta = np.array([r["ef"]-r["ref"] for r in pp])
        final.append(dict(model=tag,networks=5*len(g),**summarize(rr),
                          valid=int(np.isfinite(delta).sum()), flagged=sum(r["status"]!="ok" for r in pp),
                          mae=np.nanmean(abs(delta)),rmse=np.sqrt(np.nanmean(delta**2)),bias=np.nanmean(delta)))
        if not search:
            write(out/"by_view.csv",[dict(frame=k,**summarize([r for r in rr if r["frame"]==k]))
                                     for k in ("2CH_ED","2CH_ES","4CH_ED","4CH_ES")])
    final.sort(key=lambda r:-r["macro"])
    write(out/"scores.csv",final)
    print(out,final[0])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=["search",*GROUPS])
    parser.add_argument("--split",choices=["validation","testing"],default="validation")
    args=parser.parse_args()
    evaluate(args.name,args.split,RUNS/"reproduced"/args.name/args.split)
