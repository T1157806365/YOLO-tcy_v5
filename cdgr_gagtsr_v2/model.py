import torch
from cdgr_geobox.model import CDGRGeoBoxDualHead
from .sr import GAGTSRV2, synthetic_loss

class CDGRGAGTSRV2(CDGRGeoBoxDualHead):
    architecture='cdgr_geobox_gagtsr_v2'
    def __init__(self,cfg,*,verbose=True):
        c=cfg['model']['tir_roi_gagtsr'];super().__init__(cfg,verbose=verbose)
        if self.num_rois!=2 or self.roi_size!=640:raise ValueError('V2 requires Top2 640')
        if c.get('load_sr_pretrained',False):raise ValueError('V2 trains jointly from scratch; no V1 SR weights')
        self.sr=GAGTSRV2(c['channels'],c['blocks'],c['alpha_t'],c['alpha_rt']);self.sr_cfg=c
        self.disable_sr=False;self.disable_rgb_guide=False;self._sr_stats={}
        if verbose:print(f'[GA-GTSR V2] params={sum(p.numel() for p in self.sr.parameters()):,}; explicit RGB-dependent residual, no high-pass, joint training',flush=True)
    def _gagtsr_reconstruct(self,source,rgb,q,base):
        if self.disable_sr:return base
        out,ung,dt,dr,rx,ry=self.sr(source,rgb,q,base,guide_on=not self.disable_rgb_guide)
        if self.training:
            with torch.no_grad():
                self._sr_stats={'sr_delta_abs':(out-base).abs().mean(),'sr_zoom_x':rx.mean(),'sr_zoom_y':ry.mean(),'sr_t_delta_abs':dt.abs().mean(),'sr_rt_delta_abs':dr.abs().mean(),'sr_guide_effect_abs':(out-ung).abs().mean(),'sr_active_fraction':(torch.maximum(rx,ry)>1).float().mean()}
        return out.to(base.dtype)
    def loss(self,batch):
        self._sr_stats={}
        try:
            total,parts=super().loss(batch);parts=dict(parts);parts.update(self._sr_stats);c=self.sr_cfg
            raw,stats=synthetic_loss(self.sr,batch,patch=c['patch_size'],weights=(c['fg_weight'],c['edge_weight'],c['cons_weight']),randomize=self.training,t_weight=c['t_weight'],gain_weight=c['gain_weight'],gain_relative=c['gain_relative'])
            ramp=min(1.,(float(getattr(self,'epoch',0))+1)/max(1,c['rec_warmup']))
            add=raw*float(c['lambda_rec'])*ramp*int(batch['rgb_img'].shape[0]);total=total+add
            parts.update(stats);parts.update(total=total.detach(),sr_rec_raw=raw.detach(),sr_rec_weighted=add.detach())
            return total,parts
        finally:self._sr_stats={}
