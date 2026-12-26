"""Full CCNN/CWT/LPF model for EVIMO2v2 motion segmentation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data import Sequence, sequence_paths, relative_key, make_split, inspect, event_input

CWT_SCALES = (1, 2, 3)
CONFIG = {'alpha_f':0.875,'alpha_e':0.293,'ve':50.,'steps':64,
          'window_ms':50.,'stride':3,'height':192,'width':256}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _events_as_channels(xy,p,t,h,w):
    raw=np.zeros((6,h,w),dtype=np.float32)
    if len(t):
        span=max(float(t[-1]-t[0]),1e-9)
        bins=np.clip(((t-t[0])*3/span).astype(np.int64),0,2)
        np.add.at(raw,(2*bins+p.astype(np.int64),xy[:,1],xy[:,0]),1)
    return np.log1p(raw)


def _pixel_streams(xy,p,h,w,steps):
    if not len(p): return np.empty((0,),np.int64),np.empty((0,steps),np.float32)
    flat=xy[:,1].astype(np.int64)*w+xy[:,0]
    order=np.argsort(flat,kind='stable')
    flat=flat[order]; pol=p[order]
    unique,start,length=np.unique(flat,return_index=True,return_counts=True)
    seq=np.empty((len(unique),steps),np.float32)
    # Keep chronological most-recent events per pixel, pad short histories with last observed event.
    for i,(begin,count) in enumerate(zip(start,length)):
        vals=pol[begin+max(0,count-steps):begin+count].astype(np.float32)
        seq[i,:len(vals)]=vals
        seq[i,len(vals):]=vals[-1]
    return unique,seq


def _trajectory(seq,alpha_f,alpha_e,ve):
    n,t=seq.shape
    # One independent zero-initialized state for each pixel sequence.
    u=np.zeros(n,np.float32); e=u.copy(); y=u.copy(); traj=np.empty_like(seq)
    af=math.exp(-alpha_f); ae=math.exp(-alpha_e)
    for k in range(t):
        stimulus=seq[:,k]
        u=af*u+stimulus
        y=1./(1.+np.exp(-np.clip(u-e,-60.,60.)))
        traj[:,k]=y
        e=ae*e+ve*y
    return traj


def representation(xy,p,t,h,w,steps=64,alpha_f=.875,alpha_e=.293,ve=50.):
    """Raw 3-bin polarity voxels + signed CCNN wavelet and threshold channels."""
    xy,p,t=event_input(xy,p,t,h,w)
    out=np.zeros((8,h,w),np.float32)
    out[:6]=_events_as_channels(xy,p,t,h,w)
    if len(p)==0: return out
    ids,seq=_pixel_streams(xy,p,h,w,steps)
    for start in range(0,len(ids),2048):
        stop=start+2048
        tr=_trajectory(seq[start:stop],alpha_f,alpha_e,ve)
        # Signed first Gaussian derivative, averaged over scales 1, 2, 3.
        score=np.zeros(len(tr),np.float32)
        for scale in CWT_SCALES:
            coeff=gaussian_filter1d(tr.astype(np.float64),scale,order=1,
                                    axis=1,mode='nearest')
            score+=coeff.sum(axis=1).astype(np.float32)/len(CWT_SCALES)
        feature=np.tanh(score/max(steps/16,1))
        out[6].reshape(-1)[ids[start:stop]]=feature
        out[7].reshape(-1)[ids[start:stop]]=(score<0).astype(np.float32)
    return out


class Frames(Dataset):
    def __init__(self,root,paths,args,cache=None):
        self.root=Path(root); self.paths=list(paths)
        self.sequences=[Sequence(self.root/path) for path in paths]
        self.items=[(i,j) for i,seq in enumerate(self.sequences)
                    for j in range(0,len(seq.samples),args.stride)]
        if not self.items: raise ValueError('No aligned frames in dataset split: '+str(paths[:2]))
        if args.dynamic_subset and any('_dyn_' not in s.folder.name for s in self.sequences):
            raise ValueError('Dynamic mask rule requires _dyn_ sequences only')
        if not args.dynamic_subset and not args.foreground_ids:
            raise ValueError('Choose --dynamic-subset or audited --foreground-ids')
        self.args=args
        self.cache=Path(cache) if cache else None
        self.namespace=hashlib.sha256(json.dumps({
            'root':str(self.root.resolve()),'variant':'full','cwt_scales':CWT_SCALES,'steps':args.steps,
            'alpha_f':args.alpha_f,'alpha_e':args.alpha_e,'ve':args.ve,
            'window_ms':args.window_ms,'width':args.width,'height':args.height,
            'polarity_invert':args.polarity_invert},sort_keys=True).encode()).hexdigest()[:16]
    def __len__(self): return len(self.items)
    def __getitem__(self,index):
        i,j=self.items[index];seq=self.sequences[i];a=self.args
        xy,p,t,mask=seq.get(j,a.window_ms/1000.)
        if mask.ndim!=2: raise ValueError(f'Expected 2D mask: {seq.folder}')
        h,w=mask.shape
        xy,p,t=event_input(xy,p,t,h,w,a.polarity_invert)
        key=f'{self.namespace}_{hashlib.sha256(str(seq.folder).encode()).hexdigest()[:12]}_{j}.npy'
        path=self.cache/key if self.cache else None
        if path and path.exists():
            img=np.load(path).astype(np.float32)
        else:
            img=representation(xy,p,t,h,w,a.steps,a.alpha_f,a.alpha_e,a.ve)
            img=F.interpolate(torch.from_numpy(img)[None],size=(a.height,a.width),
                              mode='bilinear',align_corners=False)[0].numpy()
            if path:
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_name(path.name+f'.{os.getpid()}.npy')
                np.save(tmp,img.astype(np.float16))
                os.replace(tmp,path)
        if a.dynamic_subset: label=mask>0
        else: label=np.isin(mask,np.asarray(a.foreground_ids,dtype=np.int64)*1000)
        native=torch.from_numpy(label.astype(np.uint8))
        small=F.interpolate(native[None,None].float(),size=(a.height,a.width),
                            mode='nearest')[0,0]
        # Native targets permit evaluation on the original 640x480 grid.
        return torch.from_numpy(img),small,native,i


class ResidualDecoder(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        from torchvision.models import resnet34, ResNet34_Weights
        weights=ResNet34_Weights.DEFAULT if pretrained else None
        base=resnet34(weights=weights)
        original=base.conv1.weight.detach().clone()
        base.conv1=nn.Conv2d(8,64,7,stride=2,padding=3,bias=False)
        with torch.no_grad():
            base.conv1.weight.zero_()
            base.conv1.weight[:,:6]=original.mean(1,keepdim=True).repeat(1,6,1,1)*.5
            base.conv1.weight[:,6:]=original.mean(1,keepdim=True).repeat(1,2,1,1)*.5
        self.stem=nn.Sequential(base.conv1,base.bn1,base.relu)
        self.pool=base.maxpool
        self.l1,self.l2,self.l3,self.l4=base.layer1,base.layer2,base.layer3,base.layer4
        def unit(ci,co):return nn.Sequential(nn.Conv2d(ci,co,3,padding=1),
                    nn.GroupNorm(8,co),nn.ReLU(inplace=True))
        self.d3=unit(512+256,256);self.d2=unit(256+128,128)
        self.d1=unit(128+64,64);self.d0=unit(64+64,64)
        self.head=nn.Conv2d(64,1,1)
    def forward(self,x):
        input_hw=x.shape[-2:]
        s=self.stem(x); a=self.l1(self.pool(s));b=self.l2(a);c=self.l3(b);d=self.l4(c)
        def join(low,skip,layer):
            return layer(torch.cat([F.interpolate(low,size=skip.shape[-2:],mode='bilinear',
                                                 align_corners=False),skip],1))
        d=join(d,c,self.d3);d=join(d,b,self.d2);d=join(d,a,self.d1);d=join(d,s,self.d0)
        return F.interpolate(self.head(d),size=input_hw,mode='bilinear',align_corners=False)[:,0]


class Model(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        self.decoder=ResidualDecoder(pretrained)
    def forward(self,x):return self.decoder(x)


def evaluate(model,loader,device):
    model.eval()
    total=np.zeros(4,np.float64);per={};count=0
    start=time.perf_counter()
    with torch.inference_mode():
        for image,_,target,seq_id in loader:
            logits=model(image.to(device,non_blocking=True))
            pred=(F.interpolate(logits[:,None],size=target.shape[-2:],mode='bilinear',
                                align_corners=False)[:,0].sigmoid().cpu()>=.5)
            gt=target.bool()
            for k in range(len(gt)):
                tp=int((pred[k]&gt[k]).sum()); fp=int((pred[k]&~gt[k]).sum())
                fn=int((~pred[k]&gt[k]).sum())
                tn=int((~pred[k]&~gt[k]).sum())
                stats=np.array([tp,fp,fn,tn],np.float64)
                total+=stats
                key=loader.dataset.paths[int(seq_id[k])]
                per.setdefault(key,np.zeros(4,np.float64));per[key]+=stats
                count+=1
    def scores(s):
        tp,fp,fn,tn=s
        fg=tp/max(tp+fp+fn,1);bg=tn/max(tn+fp+fn,1)
        return {'iou':float(fg),'miou':float((fg+bg)/2),
                           'f1':float(2*tp/max(2*tp+fp+fn,1)),
                           'precision':float(tp/max(tp+fp,1)),
                           'recall':float(tp/max(tp+fn,1))}
    out=scores(total)
    out.update({'sequence_mean_iou':float(np.mean([scores(x)['iou'] for x in per.values()])),
                'sequences':{k:scores(v) for k,v in per.items()},
                'frames':count,'seconds':round(time.perf_counter()-start,3)})
    return out


def _atomic_save(obj,path):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)


def save_state(model,opt,epoch,best,loader_rng,path,pending,train_loss):
    _atomic_save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,
        'best':best,'pending_validation':pending,'train_loss':train_loss,
        'loader_rng':loader_rng.get_state(),'py_rng':random.getstate(),
        'np_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},path)


def run_full(root,splits,args,device):
    variant="full"
    dest=Path(args.out)/variant;dest.mkdir(parents=True,exist_ok=True)
    final=dest/'test.json'
    if args.resume and final.exists():return json.loads(final.read_text())
    seed_all(args.seed)
    try:model=Model(not args.no_pretrained).to(device)
    except Exception as exc:
        if not args.no_pretrained:raise RuntimeError('ImageNet weights unavailable; download them or add --no-pretrained to train without ImageNet initialization') from exc
        raise
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    datasets={p:Frames(root,splits[p],args,Path(args.out)/'feature_cache')
              for p in ('train','val','test')}
    gen=torch.Generator().manual_seed(args.seed)
    def loader(part):return DataLoader(datasets[part],batch_size=args.batch_size,
        shuffle=(part=='train'),num_workers=args.workers, generator=gen if part=='train' else None,
        pin_memory=device.type=='cuda',persistent_workers=args.workers>0)
    train_loader=loader('train');val_loader=loader('val');test_loader=loader('test')
    best=-1.;first=0;pending=False;loss_prev=None;last=dest/'last.pt'
    if args.resume and last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        best=ck['best'];pending=ck['pending_validation'];loss_prev=ck['train_loss']
        first=ck['epoch'] if pending else ck['epoch']+1
        gen.set_state(ck['loader_rng']);random.setstate(ck['py_rng'])
        np.random.set_state(ck['np_rng']);torch.set_rng_state(ck['torch_rng'])
        if device.type=='cuda' and ck['cuda_rng'] is not None:torch.cuda.set_rng_state_all(ck['cuda_rng'])
    for epoch in range(first,args.epochs):
        if pending:
            loss_avg=loss_prev;pending=False
            print(f'{variant} epoch {epoch+1}: retry validation from checkpoint',flush=True)
        else:
            model.train();running=0.
            for i,(x,y,_,_) in enumerate(train_loader):
                x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits=model(x)
                bce=F.binary_cross_entropy_with_logits(logits,y)
                prob=logits.sigmoid()
                dice=1-((2*(prob*y).sum((1,2))+1)/
                        (prob.sum((1,2))+y.sum((1,2))+1)).mean()
                loss=bce+dice
                if not torch.isfinite(loss):raise FloatingPointError(f'{variant}: nonfinite loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                running+=loss.item()
                if (i+1)%args.log_interval==0:
                    print(f'{variant} epoch {epoch+1}/{args.epochs} batch {i+1}/{len(train_loader)} loss {running/(i+1):.4f}',flush=True)
            loss_avg=running/len(train_loader)
            save_state(model,opt,epoch,best,gen,last,True,loss_avg)
        val=evaluate(model,val_loader,device)
        print(f'{variant} epoch {epoch+1}: loss={loss_avg:.4f} val IoU={val["iou"]:.4f}',flush=True)
        if val['iou']>best:
            best=val['iou'];_atomic_save({'model':model.state_dict(),'epoch':epoch,
                                          'val':val},dest/'best.pt')
        save_state(model,opt,epoch,best,gen,last,False,loss_avg)
    checkpoint=dest/'best.pt'
    if not checkpoint.exists():raise RuntimeError('Missing best.pt for '+variant)
    best_ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(best_ck['model'])
    test=evaluate(model,test_loader,device)
    report={'variant':variant,'seed':args.seed,'best_epoch':best_ck['epoch']+1,
            'best_val_iou':best_ck['val']['iou'],'test':test}
    final.write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inspect','split','train'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('runs/full_scale3'))
    parser.add_argument('--split',type=Path,default=Path('splits_v2.json'))
    parser.add_argument('--seed',type=int,default=2024)
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--lr',type=float,default=2e-4)
    parser.add_argument('--window-ms',type=float,default=CONFIG['window_ms'])
    parser.add_argument('--steps',type=int,default=CONFIG['steps'])
    parser.add_argument('--alpha-f',type=float,default=CONFIG['alpha_f'])
    parser.add_argument('--alpha-e',type=float,default=CONFIG['alpha_e'])
    parser.add_argument('--ve',type=float,default=CONFIG['ve'])
    parser.add_argument('--height',type=int,default=CONFIG['height'])
    parser.add_argument('--width',type=int,default=CONFIG['width'])
    parser.add_argument('--stride',type=int,default=CONFIG['stride'])
    parser.add_argument('--foreground-ids',type=int,nargs='*',default=[])
    parser.add_argument('--dynamic-subset',action='store_true')
    parser.add_argument('--polarity-invert',action='store_true')
    parser.add_argument('--no-pretrained',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--log-interval',type=int,default=50)
    args=parser.parse_args()
    if args.window_ms<=0 or args.steps<4 or args.width<32 or args.height<32 or args.stride<1 or args.batch_size<1 or args.workers<0 or args.epochs<1 or args.log_interval<1:
        parser.error('Invalid sampling, resolution, batch or training settings')
    if args.command=='inspect':return inspect(args.data,args.out,args.window_ms/1000.)
    if args.command=='split':return make_split(args.data,args.split,args.seed)
    if not args.dynamic_subset and not args.foreground_ids:
        parser.error('For audited IMO scenes use --dynamic-subset; otherwise pass --foreground-ids')
    if not args.split.exists():raise FileNotFoundError('First run: python run.py split --data DATA --split '+str(args.split))
    splits=json.loads(args.split.read_text(encoding='utf-8'))
    allpaths={relative_key(p,args.data) for p in sequence_paths(args.data)}
    for part in ('train','val','test'):
        if not splits.get(part):raise ValueError(part+' split is empty')
        if set(splits[part])-allpaths:raise ValueError(part+' split contains missing sequences')
    if any(set(splits[a])&set(splits[b]) for a,b in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Overlapping sequences across splits')
    if any('eval' in Path(p).parts for p in splits['train']+splits['val']):
        raise ValueError('Official eval sequences may only appear in test')
    args.out.mkdir(parents=True,exist_ok=True)
    protocol={k:getattr(args,k) for k in ('seed','epochs','batch_size','lr','window_ms','steps',
        'alpha_f','alpha_e','ve','height','width','stride','foreground_ids','dynamic_subset',
        'polarity_invert','no_pretrained')}
    protocol.update({'split':splits,'root':str(args.data.resolve()),
                     'variant':'full','cwt_scales':list(CWT_SCALES)})
    manifest=args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=protocol:
        raise ValueError('Protocol differs from existing output directory; choose a new --out')
    if not manifest.exists() and any(args.out.iterdir()):
        raise ValueError('Existing output has no protocol; choose a fresh --out')
    manifest.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    device=torch.device(args.device)
    result=run_full(args.data,splits,args,device)
    t=result['test']
    row={'variant':'full','seed':result['seed'],'best_epoch':result['best_epoch'],
         'val_iou':result['best_val_iou'],'test_iou':t['iou'],'test_miou':t['miou'],
         'sequence_mean_iou':t['sequence_mean_iou'],'test_f1':t['f1'],
         'test_precision':t['precision'],'test_recall':t['recall'],'frames':t['frames']}
    with (args.out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    print('full test IoU',t['iou'],flush=True)


if __name__=='__main__':main()
