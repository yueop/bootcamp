import torch
from torch import nn
from torch.nn import functional as F
import segmentation_models_pytorch as smp
import timm
from timm.models.swin_transformer import SwinTransformerBlock
from torch.utils.checkpoint import checkpoint

class Gate(nn.Module):
    def __init__(self, skip, gate):
        super().__init__()
        h=max(8,skip//2)
        self.s=nn.Conv2d(skip,h,1)
        self.g=nn.Conv2d(gate,h,1)
        self.score=nn.Sequential(nn.ReLU(),nn.Conv2d(h,1,1),nn.Sigmoid())
    def forward(self,s,x):
        return s*self.score(self.s(s)+self.g(F.interpolate(x,size=s.shape[2:],mode="bilinear",align_corners=False)))

class Variant(nn.Module):
    def __init__(self, tag, weights):
        super().__init__()
        self.base=smp.Unet("resnet34",encoder_weights=weights,in_channels=1,classes=4)
        self.tag=tag
        if tag=="C4":
            self.aux=nn.ModuleList([nn.Conv2d(c,4,1) for c in (128,64,32)])
        else:
            self.gates=nn.ModuleList([Gate(s,g) for s,g in zip((256,128,64,64),(512,256,128,64))])
    def forward(self,x):
        feats=self.base.encoder(x)[::-1]
        z=self.base.decoder.center(feats[0])
        side=[]
        for i,block in enumerate(self.base.decoder.blocks):
            skip=feats[i+1] if i<4 else None
            if self.tag=="C5" and i<4:
                skip=self.gates[i](skip,z)
            z=block(z,*feats[i+1].shape[-2:],skip_connection=skip)
            if self.tag=="C4" and self.training and 1<=i<=3:
                side.append(self.aux[i-1](z))
        out=self.base.segmentation_head(z)
        return (out,side) if side else out

class Expand(nn.Module):
    def __init__(self,c,scale=2):
        super().__init__()
        out=c//2 if scale==2 else c
        self.proj=nn.Linear(c,out*scale**2,bias=False)
        self.up=nn.PixelShuffle(scale)
        self.norm=nn.LayerNorm(out)
    def forward(self,x):
        return self.norm(self.up(self.proj(x).permute(0,3,1,2)).permute(0,2,3,1))

class SwinUNet(nn.Module):
    """384 input, Swin-T encoder, learned patch expansion and shifted-window decoder."""
    def __init__(self,pretrained):
        super().__init__()
        self.enc=timm.create_model('swin_tiny_patch4_window7_224',img_size=384,window_size=12,
                                   in_chans=1,pretrained=pretrained,num_classes=0)
        self.enc.set_grad_checkpointing(True)
        self.up=nn.ModuleList()
        self.fuse=nn.ModuleList()
        self.decoder=nn.ModuleList()
        for c,h in [(384,24),(192,48),(96,96)]:
            self.up.append(Expand(2*c))
            self.fuse.append(nn.Linear(c*2,c))
            self.decoder.append(nn.Sequential(*[SwinTransformerBlock(dim=c,input_resolution=(h,h),
                num_heads=c//32,window_size=12,shift_size=s) for s in (0,6)]))
        self.last=nn.Sequential(Expand(96,4),nn.Linear(96,4))
    def forward(self,x):
        z=self.enc.patch_embed(x)
        feats=[]
        for layer in self.enc.layers:
            z=layer(z)
            feats.append(z)
        z=self.enc.norm(z)
        for u,f,b,s in zip(self.up,self.fuse,self.decoder,feats[-2::-1]):
            z=f(torch.cat([u(z),s],-1))
            z=checkpoint(b,z,use_reentrant=False) if self.training else b(z)
        return self.last(z).permute(0,3,1,2).contiguous()

def build(tag,pretrained=True):
    wt="imagenet" if pretrained else None
    if tag in ["C4","C5"]:return Variant(tag,wt)
    if tag=="C7":return SwinUNet(pretrained)
    enc={"C0":"resnet34","C1":"efficientnet-b3","C2":"tu-convnext_tiny.fb_in1k","C3":"mit_b2"}[tag]
    return (smp.Segformer if tag=="C3" else smp.Unet)(enc,encoder_weights=wt,in_channels=1,classes=4)
