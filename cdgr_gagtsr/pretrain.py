"""Standalone paired training/validation, using existing UAV-CB loaders."""
import argparse, json, random
from pathlib import Path
import torch
from engine.runtime import load_config,preprocess_batch
from gmls_roi_hybrid.runner import build_loader
from .sr import GAGTSR,synthetic_loss

def main():
    p=argparse.ArgumentParser();p.add_argument('--cfg',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=50);p.add_argument('--batch',type=int,default=4);p.add_argument('--workers',type=int,default=4);p.add_argument('--lr',type=float,default=2e-4);p.add_argument('--no-amp',action='store_true');p.add_argument('--resume',default=None);a=p.parse_args()
    cfg=load_config(a.cfg);c=cfg['model']['tir_roi_gagtsr'];dev=torch.device(a.device);torch.manual_seed(int(cfg['train']['seed']));random.seed(int(cfg['train']['seed']))
    if dev.type=='cuda':torch.cuda.set_device(dev)
    net=GAGTSR(c['channels'],c['blocks'],c['max_alpha']).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4);amp=dev.type=='cuda' and not a.no_amp;scaler=torch.amp.GradScaler('cuda',enabled=amp)
    out=Path(c['pretrained']);out.parent.mkdir(parents=True,exist_ok=True);start=0;best=float('inf')
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=True);net.load_state_dict(ck['sr']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);start=ck['epoch'];best=ck['best']
    elif out.exists() or (out.parent/'last.pt').exists():raise FileExistsError('SR checkpoint exists; use --resume or new output path')
    train,_=build_loader(cfg,'train',a.batch,a.workers);val,_=build_loader(cfg,'val',a.batch,a.workers)
    def run(loader,training,guide_on=True):
        net.train(training);s={};n=0
        with torch.set_grad_enabled(training):
            for batch in loader:
                batch=preprocess_batch(batch,dev)
                if training:opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type,enabled=amp):
                    loss,m=synthetic_loss(net,batch,c['patch_size'],(c['fg_weight'],c['edge_weight'],c['cons_weight']),randomize=training,guide_on=guide_on)
                count=m['sr_pairs']
                if not count:continue
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite SR loss')
                if training:
                    scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);scaler.step(opt);scaler.update()
                for k,v in {**m,'loss':loss}.items():
                    if k!='sr_pairs':s[k]=s.get(k,0)+float(v)*count
                n+=count
        if not n:raise RuntimeError('No valid paired GT for SR')
        return {**{k:v/n for k,v in s.items()},'pairs':n}
    for e in range(start,a.epochs):
        tr=run(train,True);va=run(val,False);off=run(val,False,False)
        print(f'[SR {e+1:03d}/{a.epochs}] train={tr["loss"]:.6f} val={va["loss"]:.6f} L1={va["sr_l1_pred"]:.6f} bilinear={va["sr_l1_bilinear"]:.6f} FGgain={va["sr_fg_gain"]:.6f} PSNRgain={va["sr_psnr_gain"]:.3f}dB no_guide_L1={off["sr_l1_pred"]:.6f} alpha={net.alpha.item():.4f}',flush=True)
        improved=va['sr_l1_pred']<best
        if improved:best=va['sr_l1_pred']
        ck={'sr':net.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':e+1,'best':best}
        torch.save(ck,out.parent/'last.pt')
        if improved:torch.save(ck,out)
        with (out.parent/'history.jsonl').open('a') as f:f.write(json.dumps({'epoch':e+1,'train':tr,'val':va,'val_no_guide':off})+'\n')
if __name__=='__main__':main()
