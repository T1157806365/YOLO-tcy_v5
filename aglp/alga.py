"""Independent asymmetric local-to-global geometry, not an old alignment wrapper.
A small target-centered RGB query is resampled at each 2D scale hypothesis,
then matched against every valid TIR feature position by grouped convolution.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import grid, sample, box_edges, iou, visible, pair_gt


def flat(x): return x.flatten(0,1)


class ALGA(nn.Module):
    def __init__(self,c,cfg):
        super().__init__();self.cfg=cfg;d=cfg['channels']
        self.rproj=nn.Conv2d(c,d,1,bias=False);self.tproj=nn.Conv2d(c,d,1,bias=False)
        self.target=nn.Conv2d(d,1,1)
        self.refine=nn.Sequential(nn.Conv2d(d*3+1,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(64*9,64),nn.SiLU(),nn.Linear(64,4))
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('multipliers',torch.tensor(cfg['multipliers'],dtype=torch.float32))

    def forward(self,r,t,p,tm):
        # r: B*K,C,Hr,Wr; t: B,C,Ht,Wt. TIR feature extraction reused.
        b,k=p['origin'].shape[:2];n=b*k;d=self.cfg['channels'];a=flat(p['anchor']).float();h,w=t.shape[-2:]; rh,rw=r.shape[-2:]
        rr=F.normalize(self.rproj(r).float(),dim=1,eps=1e-5);tt=F.normalize(self.tproj(t).float(),dim=1,eps=1e-5)
        # Compute in FP32: correlation logits, scale, sampling grids.
        with torch.autocast(device_type=r.device.type,enabled=False):
            target=self.target(rr.float()).float(); target_prob=target.sigmoid()
            tflat=tt[:,None].expand(b,k,-1,-1,-1).reshape(n,d,h,w); valid=tm[:,None].expand(b,k,h,w).reshape(n,1,h,w).float()
            tflat=tflat*valid; dims=rr.new_tensor([w,h]); scale=(flat(p['prior'])[:,None]*self.multipliers[None,:,None]).clamp(.025,1.5)
            rad=int(self.cfg['kernel_radius']); v=torch.arange(-rad,rad+1,device=r.device,dtype=torch.float32); yy,xx=torch.meshgrid(v,v,indexing='ij'); offs=torch.stack((xx,yy),-1); gaussian=torch.exp(-offs.square().sum(-1)/(2*max(rad/2,1)**2))[None,None]
            L=[]
            for i in range(len(self.multipliers)):
                # Offsets in TIR P3 cells mapped back into normalized RGB ROI coordinates.
                q=a[:,None,None]+offs[None]/dims/scale[:,i,None,None]
                support=((q>=0)&(q<=1)).all(-1)[:,None].float()
                ker=F.normalize(sample(rr,q),dim=1,eps=1e-5);weights=gaussian*support*(.15+.85*sample(target_prob,q))
                ker=(ker*weights).contiguous()
                dot=F.conv2d(tflat.reshape(1,n*d,h,w),ker,padding=rad,groups=n).reshape(n,h,w)
                norm=F.conv2d(valid.reshape(1,n,h,w),weights.contiguous(),padding=rad,groups=n).reshape(n,h,w)
                # Mask excessive out-of-image overlap, but center remains searchable.
                ratio=norm/weights.sum((1,2,3))[:,None,None].clamp_min(1e-6)
                sim=dot/norm.clamp_min(1e-6);sim=sim-self.cfg['border_penalty']*(1-ratio).clamp_min(0)
                L.append(sim)
            corr=torch.stack(L,1); m=len(self.multipliers)
            # Mixture of dense association probability and a soft, nonzero candidate region.
            g=grid(h,w,rr); prior=flat(p['tir_prob']).reshape(n,h,w)
            pc=flat(p['tir_center']);spread=(flat(p['tir_search_extent'])/2).clamp_min(.02)
            spatial=torch.exp(-.5*((g[None]-pc[:,None,None])/spread[:,None,None]).square().sum(-1))
            prior=(prior/(prior.amax((1,2),keepdim=True).clamp_min(1e-8))*.7+.3*spatial).clamp_min(.02)
            logits=corr/self.cfg['temperature']+self.cfg['prior_weight']*prior[:,None].log()
            logits=logits.masked_fill(~valid.bool(),-1e4)
            # Select mode then local softmax across nearby locations/scales. Full distribution supervised separately.
            idx=logits.flatten(1).argmax(1); ki=idx//(h*w); pos=idx%(h*w); x=pos%w;y=pos//w
            gd=g*rr.new_tensor([w,h])-.5
            mask=(gd[None,:,:,0]-x[:,None,None]).abs()<=self.cfg['local_radius'];mask=mask&((gd[None,:,:,1]-y[:,None,None]).abs()<=self.cfg['local_radius'])
            km=(torch.arange(m,device=r.device)[None]-ki[:,None]).abs()<=1
            local=logits.masked_fill(~(mask[:,None]&km[:,:,None,None]),-1e4).flatten(1).softmax(-1).reshape(n,m,h,w)
            center=(local.sum(1)[...,None]*g[None]).sum((1,2));base=(local.sum((2,3))[...,None]*scale.log()).sum(1).exp()
            # Center-conditioned residual: same normalized ROI support in both branches.
            v=torch.linspace(-.20,.20,11,device=r.device);yy,xx=torch.meshgrid(v,v,indexing='ij');off=torch.stack((xx,yy),-1)[None]
            rp=sample(rr,a[:,None,None]+off);tp=sample(tflat,center[:,None,None]+off*base[:,None,None]);mp=sample(target_prob,a[:,None,None]+off)
            delta=self.refine(torch.cat((rp,tp,(rp-tp).abs(),mp),1)).float()
            refined=(center+delta[:,:2].tanh()*self.cfg['max_center_px']/640).clamp(0,1)
            final=(base*torch.exp(delta[:,2:].tanh()*self.cfg['max_log_scale'])).clamp(.015,1.8)
        return dict(logits=logits,coarse_center=center,coarse_scale=base,center=refined,scale=final,scales=scale,query_target=target,valid=valid,anchor=a)

    def supervise(self,g,p,batch,min_visible):
        b,k=p['origin'].shape[:2];n=b*k;r,t,valid=pair_gt(batch)
        r=r[:,None].expand(-1,k,-1).reshape(n,4);t=t[:,None].expand(-1,k,-1).reshape(n,4);ok=valid[:,None].expand(-1,k).reshape(n)
        o,z=flat(p['origin']),flat(p['extent']); a=g['anchor']; rl=torch.cat(((r[:,:2]-o)/z,r[:,2:]/z),1);edges=box_edges(rl)
        positive=ok&(visible(edges,edges.new_tensor([0,0,1,1]))>=min_visible)&((rl[:,:2]>=0)&(rl[:,:2]<=1)).all(1)
        true_scale=(t[:,2:]/rl[:,2:].clamp_min(1e-6)).clamp(.001,5)
        true_center=t[:,:2]+(a-rl[:,:2])*true_scale
        h,w=g['logits'].shape[-2:]; posgrid=grid(h,w,g['logits']); dist=((posgrid[None]-true_center[:,None,None])*posgrid.new_tensor([w,h])).square().sum(-1)
        sd=(g['scales'].log()-true_scale[:,None].log()).square().sum(-1)
        target_logits=-dist[:,None]/(2*self.cfg['target_sigma']**2)-sd[:,:,None,None]/(2*self.cfg['scale_sigma']**2)
        target_logits=target_logits.masked_fill(~g['valid'].bool(),-1e4); prob=target_logits.flatten(1).softmax(-1)
        # Geometry labels use GT location relative to predicted RGB anchor (not necessarily GT center).
        attainable=positive&((true_center>=0)&(true_center<=1)).all(1)
        # 3D distribution only when target anchor in search image; continuous geometry still supervised.
        ce=(prob*(prob.clamp_min(1e-12).log()-F.log_softmax(g['logits'].flatten(1),-1))).sum(-1)
        def avg(x,m):return (x*m).sum()/m.sum().clamp_min(1)
        corr=avg(ce,attainable)
        mapped=torch.cat((g['center']+(rl[:,:2]-a)*g['scale'],rl[:,2:]*g['scale']),1)
        coarse=torch.cat((g['coarse_center']+(rl[:,:2]-a)*g['coarse_scale'],rl[:,2:]*g['coarse_scale']),1)
        center=avg(F.smooth_l1_loss((mapped[:,:2]-t[:,:2])*80,torch.zeros_like(mapped[:,:2]),reduction='none',beta=1.).mean(-1),positive)
        size=avg(F.smooth_l1_loss(g['scale'].log(),true_scale.log(),reduction='none',beta=.2).mean(-1),positive)
        giou=avg(1-iou(box_edges(mapped),box_edges(t),giou=True),positive)
        # Explicit query heatmap supervision inside positive ROI.
        q=g['query_target']; qh,qw=q.shape[-2:]; gg=grid(qh,qw,q);td=((gg[None]-rl[:,None,None,:2])*gg.new_tensor([qw,qh])).square().sum(-1)
        y=torch.exp(-td/(2*1.5**2));log=q[:,0]; pp=log.sigmoid(); focal=-(y*(1-pp).square()*F.logsigmoid(log)+(1-y)*pp.square()*F.logsigmoid(-log));query=avg(focal.sum((1,2))/y.sum((1,2)).clamp_min(1),positive)
        # No-positive batch still has differentiable zero contributions.
        return dict(corr=corr,center=center,size=size,giou=giou,query=query),dict(positive=positive,mapped=mapped,coarse=coarse,gt_t=t,true_scale=true_scale,gt_r=rl,attainable=attainable)
