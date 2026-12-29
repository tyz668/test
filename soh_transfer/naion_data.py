"""Formal Na-ion target-domain trainer for GCNN scratch vs Li-ion MAML transfer."""
from __future__ import annotations
import csv, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def save_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")

def append_csv(path,row):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); exists=path.exists()
    with open(path,"a",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(row.keys()))
        if not exists: w.writeheader()
        w.writerow(row)

class FeatureNormalizer:
    def __init__(self,mn,mx): self.mn=np.asarray(mn,np.float32); self.mx=np.asarray(mx,np.float32)
    @classmethod
    def fit(cls,df,cache):
        mn=np.full(5,np.inf); mx=np.full(5,-np.inf)
        for _,r in df.iterrows():
            with np.load(Path(cache)/r.npz_path) as z: x=np.asarray(z["x"],np.float64)
            mn=np.minimum(mn,x.min(0)); mx=np.maximum(mx,x.max(0))
        return cls(mn-1e-5,mx+1e-5)
    def transform(self,x): return (x-self.mn)/np.maximum(self.mx-self.mn,1e-8)
    def to_dict(self): return {"min_norm":self.mn.tolist(),"max_norm":self.mx.tolist(),
        "feature_order":["volt","current","temp","quantity","dqdv"]}

class CapacityScaler:
    def __init__(self,m): self.m=float(m)
    def transform_tensor(self,x): return x/self.m
    def inverse_numpy(self,x): return np.asarray(x,np.float64)*self.m

class NaDataset(Dataset):
    def __init__(self,df,cache,norm):
        self.df=df.reset_index(drop=True); self.cache=Path(cache); self.norm=norm
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        with np.load(self.cache/r.npz_path) as z: x=np.asarray(z["x"],np.float32)
        x=self.norm.transform(x).astype(np.float32)
        nominal=float(r.nominal_capacity_ah)
        return x, {"sample_id":str(r.sample_id),"battery_id":str(r.battery_id),
          "cycle_number":int(r.cycle_number),"capacity_ah":float(r.capacity_ah),
          "q_first_ah":float(r.q_first_ah),"nominal_capacity_ah":nominal}

def make_split(manifest, split_dir, seed, ratio):
    """5% support from EVERY battery; remaining cycles are query/test."""
    split_dir=Path(split_dir); split_dir.mkdir(parents=True,exist_ok=True)
    trp=split_dir/"train_ids.json"; tep=split_dir/"test_ids.json"
    meta=split_dir/"split_meta.json"
    all_ids=set(manifest.sample_id.astype(str))
    if trp.exists() and tep.exists():
        train=json.loads(trp.read_text(encoding="utf-8"))
        test=json.loads(tep.read_text(encoding="utf-8"))
        if set(train+test) != all_ids:
            raise RuntimeError("Saved split does not exactly match current manifest. Delete split directory and rerun.")
    else:
        rng=random.Random(int(seed)); train=[]; test=[]
        for battery,grp in manifest.groupby("battery_id",sort=True):
            ids=grp.sort_values("cycle_number").sample_id.astype(str).tolist()
            if len(ids)<2: raise RuntimeError(f"Battery {battery} has fewer than 2 samples.")
            n=max(1,int(round(len(ids)*float(ratio)))); n=min(n,len(ids)-1)
            chosen=set(rng.sample(ids,n))
            train += [x for x in ids if x in chosen]
            test += [x for x in ids if x not in chosen]
        rng.shuffle(train); rng.shuffle(test)
        trp.write_text(json.dumps(train,ensure_ascii=False,indent=2),encoding="utf-8")
        tep.write_text(json.dumps(test,ensure_ascii=False,indent=2),encoding="utf-8")
        save_json(meta,{"seed":int(seed),"train_ratio":float(ratio),"split_mode":"per_battery_fewshot",
                        "train_num":len(train),"test_num":len(test),"total":len(manifest),
                        "battery_num":int(manifest.battery_id.nunique())})
    ts,es=set(train),set(test)
    a=manifest[manifest.sample_id.astype(str).isin(ts)].copy()
    b=manifest[manifest.sample_id.astype(str).isin(es)].copy()
    print(f"Na-ion split: seed={seed}, per_battery_fewshot, train={len(a)}, test={len(b)}, batteries={manifest.battery_id.nunique()}")
    return a,b

def r2_score(y,p):
    y=np.asarray(y); p=np.asarray(p); den=np.square(y-y.mean()).sum()
    return float(1.-np.square(p-y).sum()/den) if den>0 else float("nan")

class Metrics:
    def __init__(self,scaler,collect=False):
        self.s=scaler; self.collect=collect; self.loss=0.; self.n=0; self.rows=[]
    @staticmethod
    def li(v):
        if torch.is_tensor(v): return v.detach().cpu().numpy().reshape(-1).tolist()
        return [v] if isinstance(v,str) else list(v)
    def update(self,loss,out,label,meta):
        pn=out.detach().cpu().numpy().reshape(-1); tn=label.detach().cpu().numpy().reshape(-1)
        pc=self.s.inverse_numpy(pn); tc=self.s.inverse_numpy(tn); n=len(pc)
        self.loss+=float(loss)*n; self.n+=n
        ids=self.li(meta["sample_id"]); bats=self.li(meta["battery_id"]); cycs=self.li(meta["cycle_number"])
        qf=np.asarray(self.li(meta["q_first_ah"]),float); nom=np.asarray(self.li(meta["nominal_capacity_ah"]),float)
        for i in range(n):
            self.rows.append({"sample_id":str(ids[i]),"battery_id":str(bats[i]),"cycle_number":int(cycs[i]),
              "capacity_true_ah":float(tc[i]),"capacity_pred_ah":float(pc[i]),"q_first_ah":float(qf[i]),
              "nominal_capacity_ah":float(nom[i]),
              "soh_first_true_percent":float(tc[i]/qf[i]*100),"soh_first_pred_percent":float(pc[i]/qf[i]*100),
              "soh_nominal_true_percent":float(tc[i]/nom[i]*100),"soh_nominal_pred_percent":float(pc[i]/nom[i]*100)})
    def compute(self):
        d=pd.DataFrame(self.rows); y=d.capacity_true_ah.to_numpy(); p=d.capacity_pred_ah.to_numpy()
        f=d.soh_first_true_percent.to_numpy(); fp=d.soh_first_pred_percent.to_numpy()
        no=d.soh_nominal_true_percent.to_numpy(); nop=d.soh_nominal_pred_percent.to_numpy()
        return {"loss":self.loss/self.n,"num_samples":self.n,
          "capacity_rmse_ah":float(np.sqrt(np.mean((p-y)**2))),"capacity_mae_ah":float(np.mean(np.abs(p-y))),
          "capacity_r2":r2_score(y,p),
          "soh_first_rmse_percent":float(np.sqrt(np.mean((fp-f)**2))),
          "soh_first_mae_percent":float(np.mean(np.abs(fp-f))),
          "soh_nominal_rmse_percent":float(np.sqrt(np.mean((nop-no)**2))),
          "soh_nominal_mae_percent":float(np.mean(np.abs(nop-no)))}
    def frame(self): return pd.DataFrame(self.rows)

