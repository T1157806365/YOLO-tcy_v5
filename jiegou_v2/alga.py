"""Independent asymmetric local-to-global geometry, not an old alignment wrapper.
A small target-centered RGB query is resampled at each 2D scale hypothesis,
then matched against every valid TIR feature position by grouped convolution.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import grid, sample, box_edges, iou, visible, pair_gt
from .fft_corr import prepare_fft, correlate_fft
from .alignment_prior import build_prior  # AGLP_EXACT_INTERFACE_V1
from .alga_dmls import init_dmls, forward_dmls, moment_losses  # FFTD_DMLS_GTGA_CDGR_V1
from .alga_dmls_no_cdgr import forward_no_cdgr  # FFTD_DMLS_GTGA_NO_CDGR_V1


def flat(x): return x.flatten(0,1)


class ALGA(nn.Module):
    def __init__(self,c,cfg,p2_channels=None):
        super().__init__();self.cfg=cfg;d=cfg['channels']
        self.rproj=nn.Conv2d(c,d,1,bias=False);self.tproj=nn.Conv2d(c,d,1,bias=False)
        self.target=nn.Conv2d(d,1,1)
        self.no_cdgr=cfg.get('estimator','original')=='dmls_gtga_no_cdgr'
        if not self.no_cdgr:
            self.refine=nn.Sequential(nn.Conv2d(d*3+1,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(64*9,64),nn.SiLU(),nn.Linear(64,4))
            nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('multipliers',torch.cartesian_prod(torch.tensor(cfg['scale_x']),torch.tensor(cfg['scale_y'])).float())
        c2=p2_channels or c; f=cfg['p2_channels']; self.r2proj=nn.Conv2d(c2,f,1,bias=False);self.t2proj=nn.Conv2d(c2,f,1,bias=False)
        self.anchor_head=nn.Conv2d(f,1,1);nn.init.zeros_(self.anchor_head.weight);nn.init.constant_(self.anchor_head.bias,-4.);self.quality=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))

        self.dmls_mode=cfg.get('estimator','original') in ('dmls_gtga_cdgr','dmls_gtga_no_cdgr')
        if self.dmls_mode:
            if cfg['hypotheses']!=1 or cfg['scale_x']!=[1.0] or cfg['scale_y']!=[1.0]:raise ValueError('DMLS requires single scale and single hypothesis')
            init_dmls(self,f)

    @staticmethod
    def prepare_prior(region,query,tir_field,settings):
        return build_prior(region,query,tir_field,settings)

    def forward(self,r,t,p,tm,r2=None,t2=None,tm2=None,feedback=0.):
        # Disable AMP before projection, not after projection. This also protects
        # the projection/normalization backward path and keeps all grids FP32.
        with torch.autocast(device_type=r.device.type,enabled=False):
            return self._forward_fp32(r.float(),t.float(),p,tm,
                                      None if r2 is None else r2.float(),
                                      None if t2 is None else t2.float(),tm2,feedback)

    def _forward_fp32(self,r,t,p,tm,r2=None,t2=None,tm2=None,feedback=0.):
        if self.no_cdgr:return forward_no_cdgr(self,r,t,p,tm,r2,t2,tm2,0.)
        if self.dmls_mode:return forward_dmls(self,r,t,p,tm,r2,t2,tm2,feedback)
        # r: B*K,C,Hr,Wr; t: B,C,Ht,Wt. TIR feature extraction reused.
        b,k=p['origin'].shape[:2];n=b*k;d=self.cfg['channels'];a=flat(p['anchor']).float();h,w=t.shape[-2:]; rh,rw=r.shape[-2:]
        rr=F.normalize(self.rproj(r).float(),dim=1,eps=1e-4);tt=F.normalize(self.tproj(t).float(),dim=1,eps=1e-4)
        r2=r if r2 is None else r2;t2=t if t2 is None else t2;tm2=tm if tm2 is None else tm2
        rr2=F.normalize(self.r2proj(r2).float(),dim=1,eps=1e-4);tt2=F.normalize(self.t2proj(t2).float(),dim=1,eps=1e-4)
        # Compute in FP32: correlation logits, scale, sampling grids.
        with torch.autocast(device_type=r.device.type,enabled=False):
            target=self.target(rr.float()).float(); target_prob=target.sigmoid()
            a0=a; ah=self.anchor_head(rr2).float();ahh,ahw=ah.shape[-2:];ag=grid(ahh,ahw,ah);ad=(ag[None]-a0[:,None,None]).square().sum(-1)
            # Local center prior is soft: a target elsewhere inside a compensation ROI can still be recovered.
            asl=ah[:,0]-ad.clamp_max(self.cfg['anchor_radius']**2)/(2*self.cfg['anchor_sigma']**2);ai=asl.detach().flatten(1).argmax(-1);ac=ag.reshape(-1,2)[ai]
            anear=((ag[None]-ac[:,None,None]).abs()*ag.new_tensor([ahw,ahh])).amax(-1)<=2
            ap=asl.masked_fill(~anear,-1e4).flatten(1).softmax(-1).reshape_as(ad);a=a0  # Disable HR anchor refinement
            tflat=tt[:,None].expand(b,k,-1,-1,-1).reshape(n,d,h,w); valid=tm[:,None].expand(b,k,h,w).reshape(n,1,h,w).float()
            tflat=tflat*valid; dims=rr.new_tensor([w,h]); scale=(flat(p['prior'])[:,None]*self.multipliers[None]).clamp(.025,1.5)
            rad=int(self.cfg['kernel_radius']); v=torch.arange(-rad,rad+1,device=r.device,dtype=torch.float32); yy,xx=torch.meshgrid(v,v,indexing='ij'); offs=torch.stack((xx,yy),-1); gaussian=torch.exp(-offs.square().sum(-1)/(2*max(rad/2,1)**2))[None,None]
            # Optional FFT: exact linear correlation with cached search spectra.
            # Keep the original spatial path for old configs and ablations.
            use_fft=self.cfg.get('use_fft',False)
            if not isinstance(use_fft,bool):raise ValueError('alga.use_fft must be a YAML boolean')
            if use_fft:
                t_fft=prepare_fft(tflat,rad);v_fft=prepare_fft(valid,rad)
            L=[]
            for i in range(len(self.multipliers)):
                # Offsets in TIR P3 cells mapped back into normalized RGB ROI coordinates.
                q=a[:,None,None]+offs[None]/dims/scale[:,i,None,None]
                support=((q>=0)&(q<=1)).all(-1)[:,None].float()
                ker=F.normalize(sample(rr,q),dim=1,eps=1e-4);weights=gaussian*support*(.15+.85*sample(target_prob,q))
                ker=(ker*weights).contiguous()
                if use_fft:
                    dot=correlate_fft(t_fft,ker)
                    norm=correlate_fft(v_fft,weights.contiguous())
                    # Remove FP32 FFT roundoff in mathematically empty support.
                    nonempty=norm>1e-5
                    dot=torch.where(nonempty,dot,torch.zeros_like(dot))
                    norm=torch.where(nonempty,norm,torch.zeros_like(norm))
                else:
                    dot=F.conv2d(tflat.reshape(1,n*d,h,w),ker,padding=rad,groups=n).reshape(n,h,w)
                    norm=F.conv2d(valid.reshape(1,n,h,w),weights.contiguous(),padding=rad,groups=n).reshape(n,h,w)
                # Mask excessive out-of-image overlap, but center remains searchable.
                ratio=norm/weights.sum((1,2,3))[:,None,None].clamp_min(1e-6)
                sim=dot/norm.clamp_min(1e-4);sim=sim-self.cfg['border_penalty']*(1-ratio).clamp_min(0)
                L.append(sim)
            corr=torch.stack(L,1); m=len(self.multipliers)
            # Three independent semantic hypotheses jointly provide spatial and scale priors.
            g=grid(h,w,rr); prior=flat(p['tir_prob']).reshape(n,h,w)
            hc=flat(p['hyp_center']);he=flat(p['hyp_extent'])/2;hs=flat(p['hyp_scale']);hp=flat(p['hyp_prob'])
            spatial=torch.exp(-.5*((g[None,None]-hc[:,:,None,None])/he[:,:,None,None].clamp_min(.02)).square().sum(-1))
            scale_prob=torch.exp(-.5*((scale[:,:,None].log()-hs[:,None].log())/self.cfg['scale_sigma']).square().sum(-1))
            mix=torch.einsum('nj,nmj,njhw->nmhw',hp,scale_prob,spatial)
            prior=(.02+.48*prior[:,None]/prior.amax((1,2),keepdim=True)[:,None].clamp_min(1e-8)+.5*mix)
            logits=(corr/self.cfg['temperature']+self.cfg['prior_weight']*prior.log()).masked_fill(~valid.bool(),-1e4)
            # Spatially distinct modes, each retains its own 2D scale.
            work=logits.detach().clone();centers=[];bases=[];scores=[];gd=g*rr.new_tensor([w,h])-.5
            for _ in range(self.cfg['hypotheses']):
                idx=work.flatten(1).argmax(1);ki=idx//(h*w);pos=idx%(h*w);x=pos%w;y=pos//w
                md=torch.maximum((gd[None,:,:,0]-x[:,None,None]).abs(),(gd[None,:,:,1]-y[:,None,None]).abs());mask=md<=self.cfg['local_radius']
                km=(self.multipliers.log()[None]-self.multipliers[ki,None].log()).abs().amax(-1)<=.42
                local=logits.masked_fill(~(mask[:,None]&km[:,:,None,None]),-1e4).flatten(1).softmax(-1).reshape(n,m,h,w)
                centers.append((local.sum(1)[...,None]*g[None]).sum((1,2)));bases.append((local.sum((2,3))[...,None]*scale.log()).sum(1).exp());scores.append(logits.flatten(1).gather(1,idx[:,None]).squeeze(1));work=work.masked_fill(md[:,None]<=self.cfg['local_radius']*2,-1e4)
            centers=torch.stack(centers,1);bases=torch.stack(bases,1);scores=torch.stack(scores,1)
            # Local P2 matching: configurable search radius and query support.
            h2,w2=tt2.shape[-2:];d2=tt2.shape[1];t2flat=tt2[:,None].expand(b,k,-1,-1,-1).reshape(n,d2,h2,w2);v2=tm2[:,None].expand(b,k,h2,w2).reshape(n,1,h2,w2).float();t2flat=t2flat*v2
            z2=rr.new_tensor([w2,h2]);rv=torch.arange(-self.cfg['p2_radius'],self.cfg['p2_radius']+1,device=r.device,dtype=torch.float32);fy,fx=torch.meshgrid(rv,rv,indexing='ij');f_off=torch.stack((fx,fy),-1).reshape(-1,2)/z2
            # P2 support is independent of P3 kernel; absent key preserves old behaviour.
            p2kr=int(self.cfg.get('p2_kernel_radius',rad))
            if p2kr<0:raise ValueError('p2_kernel_radius must be nonnegative')
            pv=torch.arange(-p2kr,p2kr+1,device=r.device,dtype=torch.float32)
            py,px=torch.meshgrid(pv,pv,indexing='ij');p2offs=torch.stack((px,py),-1)
            p2gaussian=torch.exp(-p2offs.square().sum(-1)/(2*max(p2kr/2,1)**2))[None,None]
            fc=centers[:,:,None]+f_off[None,None];j=centers.shape[1];l=fc.shape[2];off=p2offs.reshape(-1,2);ks=off.shape[0]
            rq=a[:,None,None]+off[None,None]/z2/bases[:,:,None];rk=F.normalize(sample(rr2,rq),dim=1,eps=1e-4);rwgt=p2gaussian.reshape(1,1,ks)*((rq>=0)&(rq<=1)).all(-1)*(.15+.85*sample(ah.sigmoid(),rq)[:,0]);
            tq=fc[:,:,:,None]+off[None,None,None]/z2; tq=tq.reshape(n,j*l,ks,2)
            tk=sample(t2flat,tq).reshape(n,d2,j,l,ks);vv=sample(v2,tq).reshape(n,j,l,ks)
            fine=(tk*rk[:,:,:,None,:]*rwgt[:,None,:,None,:]).sum((1,4))/(vv*rwgt[:,:,None]).sum(-1).clamp_min(1e-4)
            fine_valid=(sample(v2,fc)[:,0]>.5);fine_logits=(scores[:,:,None]+self.cfg['p2_weight']*fine/self.cfg['temperature']).masked_fill(~fine_valid,-1e4)
            pick=fine_logits.flatten(1).argmax(1)//l;row=torch.arange(n,device=r.device);fl=fine_logits[row,pick];fprob=fl.softmax(-1);center=(fc[row,pick]*fprob[...,None]).sum(1).clamp(0,1);base=bases[row,pick]
            p3_center=centers[:,0];p3_scale=bases[:,0]
            # Center-conditioned residual: same normalized ROI support in both branches.
            v=torch.linspace(-.20,.20,11,device=r.device);yy,xx=torch.meshgrid(v,v,indexing='ij');off=torch.stack((xx,yy),-1)[None]
            rp=sample(rr,a[:,None,None]+off);tp=sample(tflat,center[:,None,None]+off*base[:,None,None]);mp=sample(target_prob,a[:,None,None]+off)
            ref_input=torch.cat((rp,tp,(rp-tp).abs(),mp),1);delta=self.refine(ref_input).float()
            refined=(center+delta[:,:2].tanh()*self.cfg['max_center_px']/640).clamp(0,1)
            final=(base*torch.exp(delta[:,2:].tanh()*self.cfg['max_log_scale'])).clamp(.015,1.8)
            # Detection feedback only to continuous residual head, not discrete search or ACRI.
            dd=self.refine(ref_input.detach()).float() if feedback>0 else delta.detach()
            dc=(center.detach()+dd[:,:2].tanh()*self.cfg['max_center_px']/640).clamp(0,1);ds=(base.detach()*torch.exp(dd[:,2:].tanh()*self.cfg['max_log_scale'])).clamp(.015,1.8)
            # Preserve exact forward geometry; scale only the residual head gradient.
            dc=refined.detach()+feedback*(dc-dc.detach());ds=final.detach()+feedback*(ds-ds.detach())
            # Quality is independently supervised. Features detached to prevent a shortcut via the gate.
            vals=scores.topk(2,dim=1).values;pp=logits.flatten(1).softmax(-1);entropy=-(pp*pp.clamp_min(1e-12).log()).sum(-1)/torch.log(pp.new_tensor(pp.shape[-1]))
            vgrid=grid(16,16,rr);qvalid=refined[:,None,None]+(vgrid[None]-a[:,None,None])*final[:,None,None];valid_ratio=sample(valid,qvalid).mean((1,2,3));anchor_response=sample(ah.sigmoid(),a[:,None,None])[:,0,0,0]
            features=torch.stack((vals[:,0]/10,(vals[:,0]-vals[:,1]),entropy,delta[:,:2].tanh().norm(dim=-1),delta[:,2:].tanh().norm(dim=-1),fine.max(-1).values.max(-1).values,anchor_response,valid_ratio),-1)
            quality=self.quality(features.detach()).squeeze(-1)
        return dict(logits=logits,coarse_center=p3_center,coarse_scale=p3_scale,p2_center=center,p2_scale=base,center=refined,scale=final,det_center=dc,det_scale=ds,scales=scale,query_target=target,valid=valid,anchor=a,anchor0=a0,anchor_heat=ah,fine_logits=fine_logits,fine_centers=fc,fine_scales=bases,fine_valid=fine_valid,quality_logit=quality)

    def _supervise_original(self,g,p,batch,min_visible):
        b,k=p['origin'].shape[:2];n=b*k;r,t,valid=pair_gt(batch)
        r=r[:,None].expand(-1,k,-1).reshape(n,4);t=t[:,None].expand(-1,k,-1).reshape(n,4);ok=valid[:,None].expand(-1,k).reshape(n)
        o,z=flat(p['origin']),flat(p['extent']); a=g['anchor']; rl=torch.cat(((r[:,:2]-o)/z,r[:,2:]/z),1);edges=box_edges(rl)
        positive=ok&(visible(edges,edges.new_tensor([0,0,1,1]))>=min_visible)&((rl[:,:2]>=0)&(rl[:,:2]<=1)).all(1)
        true_scale=(t[:,2:]/rl[:,2:].clamp_min(1e-6)).clamp(.001,5)
        true_center=t[:,:2]+(a-rl[:,:2])*true_scale
        h,w=g['logits'].shape[-2:]; posgrid=grid(h,w,g['logits']);
        def avg(x,m):return (x*m).sum()/m.sum().clamp_min(1)
        # Label hypotheses by mapped GT IoU; retain Gaussian distance fallback for zero-IoU hypotheses.
        with torch.no_grad():
            sc=g['scales'].detach(); mc=posgrid[None,None]+(rl[:,:2]-a.detach())[:,None,None,None]*sc[:,:,None,None];mw=(rl[:,None,2:]*sc)[:,:,None,None].expand_as(mc)
            qi=iou(box_edges(torch.cat((mc,mw),-1)),box_edges(t)[:,None,None,None]);dist=((posgrid[None]-true_center.detach()[:,None,None])*posgrid.new_tensor([w,h])).square().sum(-1)
            sd=(sc.log()-true_scale[:,None].log()).square().sum(-1);target_logits=qi/self.cfg['quality_temperature']-.15*dist[:,None]/(2*self.cfg['target_sigma']**2)-.15*sd[:,:,None,None]/(2*self.cfg['scale_sigma']**2);prob=target_logits.masked_fill(~g['valid'].bool(),-1e4).flatten(1).softmax(-1)
            fc=g['fine_centers'].detach();fs=g['fine_scales'].detach();fm=fc+(rl[:,:2]-a.detach())[:,None,None]*fs[:,:,None];fw=(rl[:,None,2:]*fs)[:,:,None].expand_as(fm);fi=iou(box_edges(torch.cat((fm,fw),-1)),box_edges(t)[:,None,None]);fd=((fc-true_center.detach()[:,None,None])*fc.new_tensor([w*2,h*2])).square().sum(-1);ft=(fi/self.cfg['quality_temperature']-.1*fd).masked_fill(~g['fine_valid'],-1e4).flatten(1).softmax(-1)
            fine_ok=positive&((fd.masked_fill(~g['fine_valid'],1e9)).flatten(1).amin(1)<(self.cfg['p2_radius']+2)**2)
        attainable=positive&((true_center>=0)&(true_center<=1)).all(1)
        corr=avg((prob*(prob.clamp_min(1e-12).log()-F.log_softmax(g['logits'].flatten(1),-1))).sum(-1),attainable)
        p2_corr=avg((ft*(ft.clamp_min(1e-12).log()-F.log_softmax(g['fine_logits'].flatten(1),-1))).sum(-1),fine_ok)
        mapped=torch.cat((g['center']+(rl[:,:2]-a)*g['scale'],rl[:,2:]*g['scale']),1)
        coarse=torch.cat((g['coarse_center']+(rl[:,:2]-a)*g['coarse_scale'],rl[:,2:]*g['coarse_scale']),1)
        center=avg(F.smooth_l1_loss((mapped[:,:2]-t[:,:2])*80,torch.zeros_like(mapped[:,:2]),reduction='none',beta=1.).mean(-1),positive)
        size=avg(F.smooth_l1_loss(g['scale'].log(),true_scale.log(),reduction='none',beta=.2).mean(-1),positive)
        giou=avg(1-iou(box_edges(mapped),box_edges(t),giou=True),positive)
        # Explicit query heatmap supervision inside positive ROI.
        q=g['query_target']; qh,qw=q.shape[-2:]; gg=grid(qh,qw,q);td=((gg[None]-rl[:,None,None,:2])*gg.new_tensor([qw,qh])).square().sum(-1)
        y=torch.exp(-td/(2*1.5**2));log=q[:,0]; pp=log.sigmoid(); focal=-(y*(1-pp).square()*F.logsigmoid(log)+(1-y)*pp.square()*F.logsigmoid(-log));query=avg(focal.sum((1,2))/y.sum((1,2)).clamp_min(1),positive)
        # No-positive batch still has differentiable zero contributions.
        anchor_center=avg(F.smooth_l1_loss((a-rl[:,:2])*10,torch.zeros_like(a),reduction='none',beta=.1).mean(-1),positive)
        ah=g['anchor_heat'][:,0];hh,ww=ah.shape[-2:];ag=grid(hh,ww,ah);ad=((ag[None]-rl[:,None,None,:2])*ag.new_tensor([ww,hh])).square().sum(-1);ay=torch.exp(-ad/(2*1.5**2));ap=ah.sigmoid();af=-(ay*(1-ap).square()*F.logsigmoid(ah)+(1-ay)*ap.square()*F.logsigmoid(-ah));anchor=anchor_center+.25*avg(af.sum((1,2))/ay.sum((1,2)).clamp_min(1),positive)
        with torch.no_grad():
            qo=g['center']-a*g['scale'];rect=torch.cat((qo,qo+g['scale']),-1).clamp(0,1);tc=visible(box_edges(t),rect);qt=iou(box_edges(mapped),box_edges(t))*tc*positive
        quality=avg(F.binary_cross_entropy_with_logits(g['quality_logit'],qt,reduction='none'),ok)
        return dict(corr=corr,p2_corr=p2_corr,anchor=anchor,center=center,size=size,giou=giou,query=query,geometry_quality=quality),dict(positive=positive,mapped=mapped,coarse=coarse,gt_t=t,true_scale=true_scale,gt_r=rl,attainable=attainable,quality_target=qt,quality_mask=ok)

    def supervise(self,g,p,batch,min_visible):
        losses,diag=self._supervise_original(g,p,batch,min_visible)
        if self.dmls_mode:losses.update(moment_losses(g,diag,self.cfg))
        return losses,diag
