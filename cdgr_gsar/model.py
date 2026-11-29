"""Preserve CDGR-A; replace only the local TIR ROI reconstruction hook."""
from __future__ import annotations
from cdgr_geobox.model import CDGRGeoBoxDualHead
from .reconstruction import ThermalROIReconstruction


class CDGRGSAR(CDGRGeoBoxDualHead):
    architecture = 'cdgr_geobox_gsar_v1'

    def __init__(self, cfg, *, verbose=True):
        m = cfg['model']
        c = m['tir_roi_gsar']
        for key in ('jce','gpcf','shared_dsbn','mcf','scale_matched_fusion',
                    'thrf_v2','tir_guided_hr_fusion','garf_local_fusion','lcmf_local_fusion','bhlr'):
            if m.get(key, {}).get('enabled', False):
                raise ValueError(f'GSAR must start from CDGR-A, not {key}')
        if m.get('fusion') != 'add':
            raise ValueError('GSAR preserves original Add fusion')
        super().__init__(cfg, verbose=verbose)
        if self.num_rois != 2 or self.roi_size != 640:
            raise ValueError('GSAR V1 requires original Top-2 and 640 ROI')
        self.tir_gsar = ThermalROIReconstruction(int(c.get('channels',8)),
            int(c.get('blocks',2)),float(c.get('max_delta',.15)))
        self.rec_weight = float(c.get('lambda_rec',.1))
        self.rec_warmup = int(c.get('rec_warmup',10))
        self.patch_size = int(c.get('patch_size',128))
        self.edge_weight = float(c.get('edge_weight',.1))
        if min(self.rec_weight,self.rec_warmup,self.edge_weight) < 0 or self.patch_size < 16:
            raise ValueError('Invalid GSAR loss configuration')
        self.disable_sr = False
        self._sr_stats = {}
        if verbose:
            print(f'[GSAR V1] original CDGR-A + local TIR 2x residual atlas, arbitrary ROI query; '
                  f'params={sum(p.numel() for p in self.tir_gsar.parameters()):,}; '
                  f'lambda_rec={self.rec_weight:g}; no extra head / KD / modality drop', flush=True)

    def _reconstruct_tir_roi(self, source, q, base):
        if self.disable_sr:
            return base
        out, stats = self.tir_gsar(source, q, base, collect_stats=self.training)
        self._sr_stats = stats
        return out

    def loss(self, batch):
        self._sr_stats = {}
        try:
            total, parts = super().loss(batch)
            parts = dict(parts)
            parts.update(self._sr_stats)
            if self.training and self.rec_weight > 0:
                raw, stats = self.tir_gsar.reconstruction_loss(
                    batch['tir_img'], self.patch_size, self.edge_weight)
                ramp = min(1., (float(self.epoch)+1)/self.rec_warmup) if self.rec_warmup else 1.
                weighted = raw * int(batch['rgb_img'].shape[0]) * self.rec_weight * ramp
                total = total + weighted
            else:
                raw = weighted = total.detach().new_zeros(())
                ramp = 0.
                stats = {k: raw for k in ('gsar_syn_l1','gsar_syn_base_l1','gsar_syn_edge')}
            parts.update(stats)
            parts.update(total=total.detach(), gsar_rec_raw=raw.detach(),
                         gsar_rec_weighted=weighted.detach(), gsar_rec_ramp=float(ramp))
            return total, parts
        finally:
            self._sr_stats = {}
