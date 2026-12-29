import argparse, json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent))
from model_factory import Adapter
from naion_data import FeatureNormalizer, NaDataset, set_seed, r2_score, save_json
from preprocess.dataset import SlidingWindowBattery
from preprocess.pre_utils import Normalizer
MODELS=['Dummy','MLP','Transformer','CNN','LSTM']

def source(c, debug):
    for name,path in c['source_paths'].items():
        files=sorted(p.name for p in Path(path).glob('*.csv') if len(p.stem.split('_'))>=3)
        groups=sorted({'_'.join(f.split('_')[:2]) for f in files})
        if len(groups)<2: raise ValueError(f'{name}: insufficient cell groups')
        rng=random.Random(c['source_seed']+sum(map(ord,name)))
        selected=set(rng.sample(groups,max(1,min(int(len(groups)*.8),len(groups)-1))))
        tr=[f for f in files if '_'.join(f.split('_')[:2]) in selected]; rng.shuffle(tr)
        if debug: tr=tr[:40]
        ds=SlidingWindowBattery(path,tr,True,800,50,c['jobs'],True,55,1,1,False,2,True)
        if not len(ds): raise ValueError(f'{name}: no samples')
        norm=Normalizer(dfs=[ds[i][0] for i in range(min(20,len(ds)))])
        x=np.stack([norm.norm_func(a,'chuneng') for a,b in ds.battery_dataset]).astype('float32')
        y=np.array([float(np.asarray(b['label']).item())/c['source_capacity_scale'][name] for a,b in ds.battery_dataset],dtype='float32')[:,None]
        if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError(f'{name}: nonfinite samples')
        save_json(HERE/'outputs'/('debug' if debug else 'formal')/'source_splits'/f'{name}.json',{'train_groups':sorted(selected),'held_out_groups':sorted(set(groups)-selected),'train_files':tr,'scale':c['source_capacity_scale'][name],'normalizer':{k:np.asarray(v).tolist() for k,v in vars(norm).items()}})
        yield TensorDataset(torch.from_numpy(x),torch.from_numpy(y))

def fit(model, loaders, c, device, epochs, target=False):
    opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=c['learning_rate']*c['cosine_factor'])
    lossfn=nn.SmoothL1Loss(); history=[]
    for ep in range(epochs):
        model.train(); total=n=0
        for loader in loaders:
            for x,y in loader:
                x=x.float().to(device)
                y=(y['capacity_ah'] if target else y).float().reshape(-1,1).to(device)
                opt.zero_grad(); loss=lossfn(model(x),y)
                if not torch.isfinite(loss): raise ValueError('nonfinite loss')
                loss.backward(); opt.step(); total+=loss.item()*len(x); n+=len(x)
        sch.step(); history.append({'epoch':ep+1,'train_loss':total/n}); print(f'epoch {ep+1}/{epochs}: {total/n:.6f}',flush=True)
    return history

def split(c,seed):
    m=pd.read_csv(Path(c['cache_dir'])/'manifest.csv'); p=HERE/'naion_split_formal'/f'official31_perbattery_seed{seed}_ratio0p05'
    a=json.loads((p/'train_ids.json').read_text()); b=json.loads((p/'test_ids.json').read_text())
    if len(m)!=6622 or m.battery_id.nunique()!=31 or not m.sample_id.is_unique or len(a)!=331 or len(b)!=6291 or len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)&set(b) or set(a+b)!=set(m.sample_id): raise ValueError('Formal split mismatch')
    if not (m.nominal_capacity_ah==1).all() or not (m.window_len==800).all(): raise ValueError('Cache protocol mismatch')
    return m[m.sample_id.isin(a)].copy(),m[m.sample_id.isin(b)].copy()

def metrics(df):
    rows=[]
    for battery,g in [('GLOBAL',df)]+list(df.groupby('battery_id')):
        for family,den in [('capacity',1),('soh_first',g.q_first_ah/100),('soh_nominal',g.nominal_capacity_ah/100)]:
            y=np.asarray(g.capacity_ah/den); p=np.asarray(g.pred_capacity_ah/den); d=p-y
            rows.append(dict(battery_id=battery,metric_family=family,n=len(g),rmse=np.sqrt(np.mean(d*d)),mae=np.mean(np.abs(d)),r2=r2_score(y,p)))
    return pd.DataFrame(rows)

def target(name,method,seed,c,root,device,debug):
    set_seed(seed); a,b=split(c,seed)
    out=root/name/method/f'seed{seed}'; out.mkdir(parents=True,exist_ok=True)
    if name=='Dummy':
        pred=np.full(len(b),a.capacity_ah.mean())
    else:
        norm=FeatureNormalizer.fit(a,c['cache_dir']); save_json(out/'input_norm.json',norm.to_dict())
        train=DataLoader(NaDataset(a,c['cache_dir'],norm),batch_size=c['target_batch_size'],shuffle=True)
        test=DataLoader(NaDataset(b,c['cache_dir'],norm),batch_size=c['target_batch_size'])
        model=Adapter(name,c['model_options']).to(device)
        if method=='transfer': model.load_state_dict(torch.load(root/name/'source.pt',map_location=device,weights_only=True))
        h=fit(model,[train],c,device,1 if debug else c['epochs'],True); pd.DataFrame(h).to_csv(out/'history.csv',index=False)
        torch.save(model.state_dict(),out/'model.pt'); model.eval(); pred=[]
        with torch.no_grad():
            for x,_ in test: pred.extend(model(x.float().to(device)).cpu().numpy().reshape(-1))
    b=b.copy(); b['pred_capacity_ah']=pred; b.to_csv(out/'predictions.csv',index=False)
    metrics(b).to_csv(out/'metrics.csv',index=False); print(out)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=MODELS+['all'],default='all'); p.add_argument('--stage',choices=['check','pretrain','scratch','transfer','all'],default='check'); p.add_argument('--seed',type=int,choices=range(42,47)); p.add_argument('--debug',action='store_true'); a=p.parse_args()
    c=json.loads((HERE/'config.json').read_text()); device=torch.device(c['device']); root=HERE/'outputs'/('debug' if a.debug else 'formal'); root.mkdir(parents=True,exist_ok=True)
    names=MODELS if a.model=='all' else [a.model]
    if a.stage=='check':
        for s in c['seeds']: split(c,s)
        for name in names:
            if name=='Dummy': continue
            m=Adapter(name,c['model_options']).to(device); x=torch.randn(2,800,5,device=device); y=m(x); assert y.shape==(2,1); y.mean().backward(); print(name,y.shape,'OK')
        return
    if a.stage in ('pretrain','all') and any(n!='Dummy' for n in names):
        set_seed(c['source_seed']); datasets=list(source(c,a.debug))
        for name in names:
            if name=='Dummy': continue
            set_seed(c['source_seed']); model=Adapter(name,c['model_options']).to(device); out=root/name; out.mkdir(exist_ok=True)
            loaders=[DataLoader(d,batch_size=c['source_batch_size'],shuffle=True) for d in datasets]
            h=fit(model,loaders,c,device,1 if a.debug else c['epochs']); torch.save(model.state_dict(),out/'source.pt'); pd.DataFrame(h).to_csv(out/'source_history.csv',index=False)
        del datasets
    for name in names:
        for seed in ([a.seed] if a.seed is not None else c['seeds']):
            if a.stage in ('scratch','all'): target(name,'scratch',seed,c,root,device,a.debug)
            if a.stage in ('transfer','all') and name!='Dummy': target(name,'transfer',seed,c,root,device,a.debug)
if __name__=='__main__': main()
