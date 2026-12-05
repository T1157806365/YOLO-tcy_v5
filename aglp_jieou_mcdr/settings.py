"""Configuration switches and checkpoint compatibility for the standalone package."""
from copy import deepcopy


def choices(m):
    ab=m.get('ablation',{})
    a=ab.get('use_acri',True); g=ab.get('use_alga',True)
    if not isinstance(a,bool) or not isinstance(g,bool):raise ValueError('use_acri/use_alga must be YAML booleans')
    mode=m.get('fusion','reliability' if ab.get('use_reliability_fusion',True) else 'add')
    if not isinstance(mode,str) or mode.lower() not in ('reliability','add','concat'):raise ValueError('model.fusion must be reliability, add or concat')
    mode=mode.lower()
    side=ab.get('fixed_roi_size',640)
    if isinstance(side,bool) or not isinstance(side,(int,float)) or not 32<=side<=1920:raise ValueError('fixed_roi_size must be 32..1920')
    return a,g,mode,float(side)


def model_signature(m):
    a,g,f,side=choices(m); m=deepcopy(m);m.pop('fusion',None);ab=m.pop('ablation',{})
    if not g and ab.get('no_alga_geometry','identity')!='identity':raise ValueError('Only strict identity is supported when ALGA is disabled')
    m['ablation']=dict(use_acri=a,use_alga=g,fusion=f,fixed_roi_size=side if not a else None)
    return m


def validate(cfg):
    m=cfg['model'];a,g,f,side=choices(m)
    if m['alga'].get('estimator')!='dmls_gtga_no_cdgr' or m['alga'].get('use_fft') is not True:raise ValueError('aglp_jieou requires FFT-DMLS-GTGA-NoCDGR')
    if cfg['gradient']['det_to_geometry']!=0:raise ValueError('NoCDGR requires zero detection-to-geometry feedback')
    if any(float(cfg['loss'].get(k,0))!=0 for k in ('mono_rgb','mono_tir')):raise ValueError('Mono Loss is not part of aglp_jieou')
    dec=cfg.get('decoupling',{}).get('enabled',True)
    if not isinstance(dec,bool) or (not dec and not(a and g)):raise ValueError('Legacy reference path is available only when ACRI and ALGA are both enabled')
    model_signature(m)
    from .mcdr import options
    options(m['acri'])
    if not(a and g and dec):raise ValueError('MCDR requires ACRI + ALGA + decoupled interface; use original aglp_jieou for legacy ablations')
