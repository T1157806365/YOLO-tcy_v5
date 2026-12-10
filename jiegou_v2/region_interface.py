"""Public region and shared semantic field contracts; no ACRI/ALGA dependency."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class RegionGeometry:
    origin: torch.Tensor
    extent: torch.Tensor
    anchor: torch.Tensor

    @classmethod
    def from_mapping(cls, p):
        return cls(p['origin'], p['extent'], p['anchor'])

    def as_dict(self):
        return dict(origin=self.origin, extent=self.extent, anchor=self.anchor)

@dataclass(frozen=True)
class ReferenceQuery:
    """Descriptor and estimated target size in normalized RGB high coordinates."""
    descriptor: torch.Tensor
    target_wh: torch.Tensor

@dataclass(frozen=True)
class SemanticField:
    """Global TIR semantic observations, usable independently of ACRI's ROI selector."""
    desc: torch.Tensor
    logit: torch.Tensor
    quality: torch.Tensor
    valid: torch.Tensor
    grid: torch.Tensor
    hw: tuple
    center: torch.Tensor
    wh: torch.Tensor
    sigma: torch.Tensor

    @classmethod
    def from_mapping(cls, t):
        return cls(**{key:t[key] for key in cls.__dataclass_fields__})

@dataclass(frozen=True)
class PriorSettings:
    hypotheses: int
    peak_radius: int
    context: float
    uncertainty_margin: float

    @classmethod
    def from_legacy(cls, cfg):
        # Read the original four values; do not introduce new hyperparameters.
        values={key:cfg[key] for key in cls.__dataclass_fields__}
        if not cfg.get('use_uncertainty',True):values['uncertainty_margin']=0.
        return cls(**values)

PRIOR_KEYS = ('prior','tir_prob','tir_center','tir_sigma','tir_search_extent','tir_target_wh','hyp_center','hyp_extent','hyp_scale','hyp_prob')
ALIGN_KEYS = ('origin','extent','anchor') + PRIOR_KEYS

def alignment_view(p):
    """Only geometry and correspondence prior cross the ALGA boundary."""
    return {key:p[key] for key in ALIGN_KEYS}

