"""Explicit thermal and RGB-dependent residuals. Native TIR coordinates, FP32 output.
No fixed high-pass filter. RGB branch is a difference of a shared decoder with
real versus zero structural input, so it cannot produce an RGB-independent bias.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from cdgr_gagtsr.sr import conv, RB, gray, sample, grid, degradation

class Decoder(nn.Module):
    def __init__(self, ci, c):
        super().__init__()
        self.net = nn.Sequential(conv(ci,c,1),nn.SiLU(),conv(c,c),nn.SiLU(),conv(c,16),nn.SiLU(),conv(16,1,1))
        nn.init.normal_(self.net[-1].weight,std=.01)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        x=self.net[:-1](x)
        # Avoid cancellation from quantized logits in the difference decoder.
        with torch.autocast(device_type=x.device.type,enabled=False):
            return self.net[-1](x.float())

class GAGTSRV2(nn.Module):
    def __init__(self,channels=32,blocks=6,alpha_t=.25,alpha_rt=.25):
        super().__init__(); c=int(channels)
        if c<4 or not 0<alpha_t<=.5 or not 0<alpha_rt<=.5: raise ValueError('invalid residual caps')
        self.alpha_t=float(alpha_t);self.alpha_rt=float(alpha_rt)
        self.thermal=nn.Sequential(conv(1,c),nn.SiLU(),*[RB(c) for _ in range(int(blocks))])
        self.rgb=nn.Sequential(conv(3,16),nn.SiLU(),RB(16),RB(16),conv(16,c,1))
        self.t_decode=Decoder(c+4,c);self.rt_decode=Decoder(2*c+4,c)
        self.register_buffer('sobel',torch.tensor([[[-1.,0,1],[-2,0,2],[-1,0,1]],[[-1.,-2,-1],[0,0,0],[1,2,1]]])[:,None]/8,persistent=False)
    def _one(self,source,rgb,q,base,guide_on=True):
        h,w=source.shape[-2:];oh,ow=q.shape[1:3]
        q=q.float(); xy=q*q.new_tensor([w-1,h-1]);frac=xy-torch.floor(xy)
        rx=((xy[:,0,-1,0]-xy[:,0,0,0]).abs()/max(ow-1,1)).clamp_min(1e-4).reciprocal()
        ry=((xy[:,-1,0,1]-xy[:,0,0,1]).abs()/max(oh-1,1)).clamp_min(1e-4).reciprocal()
        coord=torch.cat((frac,torch.stack((rx.log(),ry.log()),-1)[:,None,None].expand(-1,oh,ow,-1)),dim=-1).permute(0,3,1,2)
        # Allow either axis to benefit; exact identity when neither enlarges.
        active=((torch.maximum(rx,ry)-1)/.25).clamp(0,1)[:,None,None,None]
        valid=((q>=0)&(q<=1)).all(-1)[:,None].float()
        ft=sample(self.thermal(gray(source)),q);coord=coord.to(ft.dtype)
        dt=self.alpha_t*self.t_decode(torch.cat((ft,coord),1)).tanh()*active*valid
        if guide_on:
            rg=gray(rgb); sob=F.conv2d(F.pad(rg,(1,1,1,1),mode='replicate'),self.sobel)
            fr=self.rgb(torch.cat((rg,sob),1)).to(ft.dtype)
            # Same decoder, same thermal input, only RGB structure changes.
            ref=self.rt_decode(torch.cat((ft,torch.zeros_like(fr),coord),1))
            guided=self.rt_decode(torch.cat((ft,fr,coord),1))
            dr=self.alpha_rt*(guided-ref).tanh()*active*valid
        else: dr=torch.zeros_like(dt)
        # The detector receives original channel layout, with shared scalar correction.
        b=base.float(); unguided=(b+dt).clamp(0,1);out=(b+dt+dr).clamp(0,1)
        # Keep raw contributions separate from post-clip effects.
        return out,unguided,dt,dr,rx,ry
    def forward(self,source,rgb,q,base=None,guide_on=True):
        if base is None:base=sample(source.repeat_interleave(q.shape[0]//source.shape[0],0),q)
        if q.shape[0]!=rgb.shape[0] or q.shape[0]%source.shape[0] or rgb.shape[-2:]!=q.shape[1:3]:raise ValueError('SR Top-K shape mismatch')
        k=q.shape[0]//source.shape[0];rows=[]
        for i in range(len(q)):
            args=(source[i//k:i//k+1],rgb[i:i+1],q[i:i+1],base[i:i+1])
            if self.training and torch.is_grad_enabled():
                row=checkpoint(lambda a,b,c,d:self._one(a,b,c,d,guide_on),*args,use_reentrant=False)
            else:row=self._one(*args,guide_on)
            rows.append(row)
        return tuple(torch.cat([row[j] for row in rows]) for j in range(6))

    def reconstruct(self,source,rgb,q,base,guide_on=True):
        return self(source,rgb,q,base,guide_on=guide_on)[0]


def _mean(x,mask): return (x*mask).sum()/mask.sum().clamp_min(1.)
def _loss(pred,target,lr,shape,fg,w):
    diff=pred-target
    rec=(diff.square()+1e-6).sqrt().mean();fl=_mean(diff.abs(),fg)
    edge=(diff[...,1:]-diff[...,:-1]).abs().mean()+(diff[...,1:,:]-diff[...,:-1,:]).abs().mean()
    cons=(degradation(pred,shape)-lr).abs().mean()
    return rec+w[0]*fl+w[1]*edge+w[2]*cons,edge,cons

KEYS=('sr_l1_pred','sr_l1_bilinear','sr_fg_gain','sr_psnr_gain','sr_edge_loss','sr_consistency','sr_syn_delta_abs','sr_no_guide_l1','sr_guide_l1_gain','sr_guide_fg_gain','sr_gain_loss','sr_t_loss','sr_rt_effect','sr_syn_t_delta','sr_syn_rt_delta','sr_syn_valid_rgb')

def synthetic_loss(net,batch,patch=128,weights=(.5,.1,.5),randomize=True,t_weight=.5,gain_weight=.5,gain_relative=.02):
    """Paired synthetic degradation. Same target and LR for both branches.
    Gain uses GT-derived valid RGB support, including foreground emphasis.
    No unpaired or out-of-image guidance is treated as positive evidence.
    """
    tir=batch['tir_img'];rgb=batch['rgb_img'];device=tir.device;h,w=tir.shape[-2:]
    if patch>min(h,w) or patch<16:raise ValueError('bad patch size')
    losses=[];metrics=[]
    for i in range(len(tir)):
        tb=batch['tir_bboxes'][batch['tir_batch_idx'].reshape(-1)==i];rb=batch['rgb_bboxes'][batch['rgb_batch_idx'].reshape(-1)==i]
        if len(tb)!=1 or len(rb)!=1:continue
        t=tb[0].float();r=rb[0].float()
        if bool((t[2:]<=0).any() or (r[2:]<=0).any()):continue
        center=t[:2]*t.new_tensor([w-1,h-1]);jitter=(torch.rand(2,device=device)-.5)*patch*.3 if randomize else torch.zeros(2,device=device)
        origin=torch.minimum((center-(patch-1)/2+jitter).clamp_min(0),center.new_tensor([w-patch,h-patch])).round()
        qt=(grid(patch,patch,device)*(patch-1)+origin)/t.new_tensor([w-1,h-1])
        qr=(qt-t[:2])*(r[2:]/t[2:].clamp_min(1e-6))+r[:2]
        if randomize:qr=qr+(torch.rand(2,device=device)-.5)*2/rgb.new_tensor([rgb.shape[-1]-1,rgb.shape[-2]-1])
        valid=((qr>=0)&(qr<=1)).all(-1)[:,None].float();rgbp=sample(rgb[i:i+1],qr)*valid
        target=gray(sample(tir[i:i+1],qt));fg=((qt-t[:2]).abs()<=t[2:]*.75).all(-1)[:,None].float()
        if randomize:
            factors=torch.empty(2).uniform_(1.5,4).tolist();shape=tuple(max(8,round(patch/a)) for a in factors)
        else:shape=(patch//2,patch//2)
        lr=degradation(target,shape);q=grid(patch,patch,device);base=sample(lr,q)
        pred,ung,dt,dr,_,_=net(lr,rgbp,q,base)
        lg,edge,cons=_loss(pred,target,lr,shape,fg,weights);lt,_,_=_loss(ung,target,lr,shape,fg,weights)
        eg=(pred-target).abs();et=(ung-target).abs();eb=(base-target).abs()
        # Masked, foreground-emphasized relative gain. Skip gain if paired foreground is not valid.
        gm=valid*(1+4*fg); eg_m=_mean(eg,gm);et_m=_mean(et,gm)
        eligible=(fg*valid).sum()>0
        gain_pred=(base+dt.detach()+dr).clamp(0,1)
        gain_err=_mean((gain_pred-target).abs(),gm)
        gain=torch.where(eligible,F.relu(gain_err-(1-float(gain_relative))*et_m.detach()),gain_err*0)
        loss=lg+float(t_weight)*lt+float(gain_weight)*gain;losses.append(loss)
        with torch.no_grad():
            mse=(pred-target).square().mean();bmse=(base-target).square().mean()
            metrics.append(torch.stack([eg.mean(),eb.mean(),_mean(eb-eg,fg),10*torch.log10((bmse+1e-10)/(mse+1e-10)),edge,cons,(pred-base).abs().mean(),et.mean(),(et-eg).mean(),_mean(et-eg,fg),gain,lt,(pred-ung).abs().mean(),dt.abs().mean(),dr.abs().mean(),valid.mean()]))
    if not losses:
        z=sum(p.sum()*0 for p in net.parameters());return z,{**{k:z.detach() for k in KEYS},'sr_pairs':0.}
    return torch.stack(losses).mean(),{**dict(zip(KEYS,torch.stack(metrics).mean(0))), 'sr_pairs':float(len(losses))}
