import argparse,random
import torch
import numpy as np
from torch.nn import functional as F
from torch.utils.data import DataLoader
from compare import CachedFrames
from train import fit
from .core import dataset,check_split,build,RUNS,MODELS,SEEDS

class Frames(CachedFrames):
    def __init__(self,split,tag):
        self.frames=[(x,y.byte()) for x,y in dataset(split)]
        self.augment=split=="training"
        self.skip_poor_blur=False
        self.classes=4
        self.experiment=tag
        self.size=(384,384)
        self.mask_mode="nearest-exact"

def weighted(out,y):
    probs=out.softmax(1)[:,1:]
    truth=y[:,None]==torch.arange(1,4,device=y.device)[None,:,None,None]
    dice=(2*(probs*truth).sum((2,3))+1e-6)/(probs.sum((2,3))+truth.sum((2,3))+1e-6)
    return F.cross_entropy(out,y)+1-(dice[:,0]+1.5*dice[:,1]+dice[:,2]).mean()/3.5

def objective(out,y):
    if not isinstance(out,tuple):return weighted(out,y)
    main,side=out
    losses=[weighted(o,F.interpolate(y[:,None].float(),o.shape[-2:],mode="nearest-exact")[:,0].long()) for o in side]
    return (weighted(main,y)+sum(w*l for w,l in zip([.125,.25,.5],losses)))/1.875

def main(tag,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2)
    check_split()
    dest=RUNS/'c_final'/tag/str(seed)
    if (dest/"best.pth").exists():raise FileExistsError(dest)
    if not (dest/"trained").exists():
        train=Frames("training",tag)
        train.seed=seed
        val=Frames("validation",tag)
        assert len(train)==1600 and len(val)==200
        loaders=DataLoader(train,8,shuffle=True,generator=torch.Generator().manual_seed(seed)),DataLoader(val,8)
        model=build(tag)
        print(tag,seed,"training",flush=True)
        fit(model,*loaders,torch.device("cuda"),dest,epochs=30,patience=7,lr=.001,
            split="official",arch=tag,optimizer_name="adamw",weight_decay=.0001,train_loss_fn=objective)
        (dest/"trained").touch()
        del train,val,loaders,model
        torch.cuda.empty_cache()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',choices=MODELS)
    parser.add_argument('seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    main(args.tag,args.seed)
