"""Geometry-aware RGB-guided thermal SR. Images normalized to [0,1]."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def conv(a,b,k=3): return nn.Conv2d(a,b,k,padding=k//2)
class RB(nn.Module):
    def __init__(self,c):
        super().__init__(); self.body=nn.Sequential(conv(c,c),nn.SiLU(),conv(c,c))
    def forward(self,x): return x+self.body(x)

def sample(x,q):
    return F.grid_sample(x.float(),2*q.float()-1,mode='bilinear',padding_mode='border',align_corners=True)

def gray(x):
    if x.shape[1]==1:return x.float()
    return (x.float()*x.new_tensor([.299,.587,.114]).float()[None,:,None,None]).sum(1,keepdim=True)

def grid(h,w,device):
    y,x=torch.meshgrid(torch.linspace(0,1,h,device=device),torch.linspace(0,1,w,device=device),indexing='ij')
    return torch.stack((x,y),-1)[None]

class GAGTSR(nn.Module):
    def __init__(self,channels=32,blocks=6,max_alpha=.25):
        super().__init__(); c=int(channels); self.max_alpha=float(max_alpha)
        if c<4 or not .1<self.max_alpha<=.5:raise ValueError('invalid SR channels/max_alpha')
        self.rgb=nn.Sequential(conv(3,16),nn.SiLU(),RB(16),RB(16),conv(16,c,1))
        self.thermal=nn.Sequential(conv(1,c),nn.SiLU(),*[RB(c) for _ in range(int(blocks))])
        self.rproj=conv(c,c,1);self.tproj=conv(c,c,1)
        self.gate=nn.Sequential(conv(4*c+1,16,1),nn.SiLU(),conv(16,1,1))
        self.mod=conv(c,c,1)
        self.decode=nn.Sequential(conv(2*c+4,c,1),nn.SiLU(),conv(c,c),nn.SiLU(),conv(c,16),nn.SiLU(),conv(16,1,1))
        self.alpha_logit=nn.Parameter(torch.tensor(math.log(.1/(self.max_alpha-.1))))
        # Small nonzero residual: initial near-bilinear, gradients reach both encoders.
        nn.init.normal_(self.decode[-1].weight,std=.001);nn.init.zeros_(self.decode[-1].bias)
        self.register_buffer('sobel',torch.tensor([[[-1.,0,1],[-2,0,2],[-1,0,1]],[[-1.,-2,-1],[0,0,0],[1,2,1]]])[:,None]/8,persistent=False)
    @property
    def alpha(self):return self.max_alpha*self.alpha_logit.sigmoid()
    def _one(self,source,rgb,q,base,guide_on=True):
        h,w=source.shape[-2:]; oh,ow=q.shape[1:3]
        # Query coordinates are defined on original input TIR canvas.
        xy=q.float()*q.new_tensor([w-1,h-1]); frac=xy-torch.floor(xy)
        step_x=(xy[:,0,-1,0]-xy[:,0,0,0]).abs()/max(ow-1,1)
        step_y=(xy[:,-1,0,1]-xy[:,0,0,1]).abs()/max(oh-1,1)
        rx=step_x.clamp_min(1e-4).reciprocal();ry=step_y.clamp_min(1e-4).reciprocal()
        coords=torch.cat((frac,torch.stack((rx.log(),ry.log()),-1)[:,None,None].expand(-1,oh,ow,-1)),dim=-1).permute(0,3,1,2)
        ft=sample(self.thermal(gray(source)),q)
        rg=gray(rgb); sob=F.conv2d(F.pad(rg,(1,1,1,1),mode='replicate'),self.sobel)
        zr=self.rproj(self.rgb(torch.cat((rg,sob),1)));zt=self.tproj(ft)
        sim=F.cosine_similarity(zr.float(),zt.float(),dim=1,eps=1e-6)[:,None]
        g=self.gate(torch.cat((zr,zt,(zr-zt).abs(),zr*zt,sim.to(zr.dtype)),1)).sigmoid()
        if not guide_on:g=g*0
        fg=ft*(1+g*self.mod(zr).tanh())
        delta=self.decode(torch.cat((ft,fg,coords.to(ft.dtype)),1)).float().tanh()
        hp=delta-F.avg_pool2d(F.pad(delta,(1,1,1,1),mode='replicate'),3,stride=1)
        valid=((q>=0)&(q<=1)).all(-1)[:,None]
        # Smooth fade when either axis is not being enlarged; preserve exact base there.
        active=((torch.minimum(rx,ry)-1)/.25).clamp(0,1)[:,None,None,None]
        out=(gray(base)+self.alpha*hp*active*valid).clamp(0,1)
        # Preserve original channel values and exact bilinear behavior outside active region.
        out=(base.float()+(out-gray(base))).clamp(0,1)
        return out,g.float(),rx,ry
    def forward(self,source,rgb,q,base=None,guide_on=True):
        if base is None:base=sample(source,q)
        if q.shape[0]!=rgb.shape[0] or q.shape[0]%source.shape[0] or rgb.shape[-2:]!=q.shape[1:3]:raise ValueError('SR Top-K shape mismatch')
        k=q.shape[0]//source.shape[0]; outs=[]; gs=[]; rxs=[]; rys=[]
        # Per-ROI activation checkpoint: avoids retaining all dense 640x640 features.
        for i in range(len(q)):
            args=(source[i//k:i//k+1],rgb[i:i+1],q[i:i+1],base[i:i+1])
            if self.training and torch.is_grad_enabled():
                o,g,x,y=checkpoint(lambda a,b,c,d:self._one(a,b,c,d,guide_on),*args,use_reentrant=False)
            else:o,g,x,y=self._one(*args,guide_on)
            outs.append(o);gs.append(g);rxs.append(x);rys.append(y)
        return torch.cat(outs),torch.cat(gs),torch.cat(rxs),torch.cat(rys)


def degradation(y,shape):
    # Deterministic known blur/antialias operator; no noise so consistency target is defined.
    return F.interpolate(y,size=shape,mode='bilinear',align_corners=False,antialias=True)


def synthetic_loss(net,batch,patch=128,weights=(.5,.1,.5),randomize=True,guide_on=True):
    """Use unique paired GT, TIR canvas reference; GT-box affine is only a local proxy.
    Validation uses deterministic target-centered crops and 2x degradation.
    """
    tir=batch['tir_img']; rgb=batch['rgb_img']; device=tir.device; h,w=tir.shape[-2:]
    if patch>min(h,w) or patch<16:raise ValueError('bad patch size')
    losses=[]; metrics=[]
    for i in range(len(tir)):
        tb=batch['tir_bboxes'][batch['tir_batch_idx'].reshape(-1)==i];rb=batch['rgb_bboxes'][batch['rgb_batch_idx'].reshape(-1)==i]
        if len(tb)!=1 or len(rb)!=1:continue
        t=tb[0].float();r=rb[0].float()
        if bool((t[2:]<=0).any() or (r[2:]<=0).any()):continue
        # center crop in TIR pixel coordinates, with mild random target-preserving jitter
        center=t[:2]*t.new_tensor([w-1,h-1]);jitter=(torch.rand(2,device=device)-.5)*patch*.3 if randomize else torch.zeros(2,device=device)
        origin=torch.minimum((center-(patch-1)/2+jitter).clamp_min(0),center.new_tensor([w-patch,h-patch])).round()
        qt=(grid(patch,patch,device)*(patch-1)+origin)/t.new_tensor([w-1,h-1])
        qr=(qt-t[:2])* (r[2:]/t[2:].clamp_min(1e-6))+r[:2]
        if randomize:qr=qr+(torch.rand(2,device=device)-.5)*2/rgb.new_tensor([rgb.shape[-1]-1,rgb.shape[-2]-1])
        rgbp=sample(rgb[i:i+1],qr); valid=((qr>=0)&(qr<=1)).all(-1)[:,None]
        # Invalid RGB guide pixels are zeroed, target remains actual TIR patch.
        rgbp=rgbp*valid
        target=gray(sample(tir[i:i+1],qt)); fg=((qt-t[:2]).abs() <= t[2:]*.75).all(-1)[:,None].float()
        if randomize:
            factors=torch.empty(2).uniform_(1.5,4).tolist(); shape=tuple(max(8,round(patch/a)) for a in factors)
        else:shape=(patch//2,patch//2)
        lr=degradation(target,shape); q=grid(patch,patch,device);base=sample(lr,q)
        pred,g,_,_=net(lr,rgbp,q,base,guide_on=guide_on); pred=pred.float(); diff=pred-target
        rec=(diff.square()+1e-6).sqrt().mean();fg_l=(diff.abs()*fg).sum()/fg.sum().clamp_min(1)
        edge=(diff[...,1:]-diff[...,:-1]).abs().mean()+(diff[...,1:,:]-diff[...,:-1,:]).abs().mean()
        cons=(degradation(pred,shape)-lr).abs().mean()
        loss=rec+weights[0]*fg_l+weights[1]*edge+weights[2]*cons;losses.append(loss)
        with torch.no_grad():
            bl=(base-target).abs();mse=diff.square().mean();bmse=(base-target).square().mean()
            metrics.append(torch.stack([diff.abs().mean(),bl.mean(),(bl*fg).sum()/fg.sum().clamp_min(1)-fg_l,10*torch.log10((bmse+1e-10)/(mse+1e-10)),edge,cons,(pred-base).abs().mean(),g.mean(),(g*fg).sum()/fg.sum().clamp_min(1),(g*(1-fg)).sum()/(1-fg).sum().clamp_min(1)]))
    keys=('sr_l1_pred','sr_l1_bilinear','sr_fg_gain','sr_psnr_gain','sr_edge_loss','sr_consistency','sr_syn_delta_abs','sr_rgb_guide_mean','sr_rgb_guide_fg','sr_rgb_guide_bg')
    if not losses:
        z=sum(p.sum()*0 for p in net.parameters());return z,{**{k:z.detach() for k in keys},'sr_pairs':0.}
    return torch.stack(losses).mean(),{**dict(zip(keys,torch.stack(metrics).mean(0))), 'sr_pairs':float(len(losses))}
