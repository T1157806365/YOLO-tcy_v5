"""Six explicit module combinations; RF requires ALGA's geometry quality."""
from copy import deepcopy


def choices(m):
    ab=m['ablation'];a,g=ab['use_acri'],ab['use_alga'];f=m['fusion']
    if type(a) is not bool or type(g) is not bool or f not in ('add','reliability'):raise ValueError('Invalid jiegou_v2 switches')
    if f=='reliability' and not g:raise ValueError('RF requires ALGA; RF-only is undefined')
    return a,g,f,640.


def model_signature(m):
    choices(m);return deepcopy(m)


def validate(cfg):
    m=cfg['model'];a,g,f,_=choices(m)
    if m['variant']!='jiegou_v2' or m['nc']!=1:raise ValueError('Expected jiegou_v2 single-class configuration')
    if m['acri']['topk']!=2 or m['local_input']%32:raise ValueError('Fixed Top-2 and 32-divisible local input required')
    if m['alga']['estimator']!='dmls_gtga_no_cdgr' or m['alga']['use_fft'] is not True or cfg['gradient']['det_to_geometry']!=0:raise ValueError('Expected original DMLS-GTGA with detached geometry')
    if m['alga'].get('match_scope','local') not in ('local','global_fixed'):raise ValueError('Invalid ALGA match_scope')
    reuse=m['tir_reuse']
    if reuse['level'] not in ('raw','p1','p2') or reuse['early_crop'] is not True or not 1<=reuse['prior_expand']<=2:raise ValueError('ACRI owns acquisition; level=raw/p1/p2, early_crop=true, 1<=prior_expand<=2')
    if any(float(cfg['loss'].get(k,0))!=0 for k in ('mono_rgb','mono_tir')):raise ValueError('Mono Loss is not used')
    if m['acri'].get('duars',{}):raise ValueError('DUARS not supported')

    ac=m['acri']
    for key in ('use_cross_modal_interaction','use_adaptive_scale','use_uncertainty','use_complementary_selection','use_gt_assist'):
        if type(ac.get(key,True)) is not bool:raise ValueError(f'ACRI {key} must be boolean')
    if not ac.get('use_adaptive_scale',True):
        if not 1<=ac.get('fixed_rgb_crop',640)<=cfg['data']['rgb_imgsz'] or not 1<=ac.get('fixed_tir_crop',224)<=cfg['data']['tir_imgsz']:raise ValueError('Invalid fixed ROI size')
    if not ac.get('use_complementary_selection',True) and ac.get('refine',{}).get('enabled',False):raise ValueError('Disable optional ACRI-RQ before ordinary Top-2 ablation')
