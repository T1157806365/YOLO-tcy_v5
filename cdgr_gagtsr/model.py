from pathlib import Path
import torch
from cdgr_geobox.model import CDGRGeoBoxDualHead
from .sr import GAGTSR,synthetic_loss

class CDGRGAGTSR(CDGRGeoBoxDualHead):
    architecture='cdgr_geobox_gagtsr_v1'
    def __init__(self,cfg,*,verbose=True):
        c=cfg['model']['tir_roi_gagtsr']; super().__init__(cfg,verbose=verbose)
        if self.num_rois!=2 or self.roi_size!=640:raise ValueError('GA-GTSR requires Top2 640')
        self.sr=GAGTSR(c['channels'],c['blocks'],c['max_alpha']);self.sr_cfg=c
        self.disable_sr=False;self.disable_rgb_guide=False;self._sr_stats={}
        if c.get('load_sr_pretrained',True):
            path=Path(c['pretrained']);
            if not path.is_file():raise FileNotFoundError(f'Run SR pretraining first: {path}')
            self.sr.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['sr'],strict=True)
        if verbose:print(f'[GA-GTSR] params={sum(p.numel() for p in self.sr.parameters()):,}; GCDS retained; 640 ROI, RGB guided SR, original Add',flush=True)
    def _gagtsr_reconstruct(self,source,rgb,q,base):
        if self.disable_sr:return base
        out,g,rx,ry=self.sr(source,rgb,q,base,guide_on=not self.disable_rgb_guide)
        if self.training:self._sr_stats={'sr_delta_abs':(out.detach()-base.detach()).abs().mean(),'sr_zoom_x':rx.detach().mean(),'sr_zoom_y':ry.detach().mean(),'sr_roi_guide':g.detach().mean(),'sr_alpha':self.sr.alpha.detach()}
        return out.to(base.dtype)
    def loss(self,batch):
        self._sr_stats={}
        try:
            total,parts=super().loss(batch);parts=dict(parts);parts.update(self._sr_stats);c=self.sr_cfg
            raw,stats=synthetic_loss(self.sr,batch,patch=c['patch_size'],weights=(c['fg_weight'],c['edge_weight'],c['cons_weight']),randomize=self.training)
            ramp=min(1.,(float(getattr(self,'epoch',0))+1)/max(1,c['rec_warmup']))
            add=raw*float(c['lambda_rec'])*ramp*int(batch['rgb_img'].shape[0]);total=total+add
            parts.update(stats);parts.update(total=total.detach(),sr_rec_raw=raw.detach(),sr_rec_weighted=add.detach())
            return total,parts
        finally:self._sr_stats={}
