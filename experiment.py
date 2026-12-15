"""Parameter-matched study of KAN-inspired image classifiers."""
import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import sklearn
SEEDS=[11,23,37,51,73]; METHODS=['MLP','Hat-KAN','RBF-KAN','LinRBF-KAN']; TASKS=['Digits','Bars']
EPOCHS,BATCH,LR,WIDTH,K=30,128,.003,16,8
SHIFTS=['clean']+[f'{c}{s}' for c in ['noise','contrast','translate'] for s in [1,2,3]]
def bars(n,rng):
    y=np.arange(n)%4; rng.shuffle(y); a=y*np.pi/4+rng.uniform(-.13,.13,n)
    yy,xx=np.mgrid[-1:1:8j,-1:1:8j]; x=xx[None]-rng.uniform(-.2,.2,(n,1,1)); z=yy[None]-rng.uniform(-.2,.2,(n,1,1))
    c,s=np.cos(a)[:,None,None],np.sin(a)[:,None,None]; u=x*c+z*s; v=-x*s+z*c
    im=np.exp(-.5*(v/rng.uniform(.10,.22,(n,1,1)))**2)*np.exp(-.5*(u/rng.uniform(.55,.82,(n,1,1)))**8)
    im=im*rng.uniform(.65,1,(n,1,1))+rng.uniform(0,.08,(n,1,1))+rng.normal(0,.04,im.shape)
    return np.clip(im,0,1).astype('float32'),y.astype('int64')
def dataset(task,seed):
    if task=='Digits':
        d=load_digits(); x=(d.images/16).astype('float32'); y=d.target.astype('int64')
        tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=seed,stratify=y)
        tr,va=train_test_split(tr,test_size=.2,random_state=seed+1,stratify=y[tr])
        return [(x[i],y[i]) for i in [tr,va,te]],10
    rng=np.random.default_rng(seed); return [bars(n,rng) for n in [1152,288,360]],4
def corrupt(x,name,seed):
    if name=='clean': return x.copy()
    kind,s=name[:-1],int(name[-1])-1; rng=np.random.default_rng(seed+1000+10*['noise','contrast','translate'].index(kind)+s)
    if kind=='noise': return np.clip(x+rng.normal(0,[.15,.30,.45][s],x.shape),0,1).astype('float32')
    if kind=='contrast': return (x*[.75,.50,.25][s]).astype('float32')
    out=np.zeros_like(x); d=s+1
    for i,a in enumerate(rng.integers(0,4,len(x))):
        if a==0: out[i,d:,:]=x[i,:-d,:]
        elif a==1: out[i,:-d,:]=x[i,d:,:]
        elif a==2: out[i,:,d:]=x[i,:,:-d]
        else: out[i,:,:-d]=x[i,:,d:]
    return out
class Model(nn.Module):
    def __init__(self,method,nclass):
        super().__init__(); self.method=method
        if method=='MLP':
            h=round((64*K+1+nclass)*WIDTH/(64+1+nclass)); self.first=nn.Linear(64,h)
        else:
            h=WIDTH; self.first=nn.Linear(64*K,h); k=K-1 if method=='LinRBF-KAN' else K
            self.register_buffer('centers',torch.linspace(-1,1,k)); self.spacing=2/(k-1)
        self.last=nn.Linear(h,nclass)
    def forward(self,x):
        x=x.reshape(-1,64)*2-1
        if self.method!='MLP':
            z=(x.unsqueeze(-1)-self.centers)/self.spacing
            p=(1-z.abs()).clamp_min(0) if self.method=='Hat-KAN' else torch.exp(-z.square())
            if self.method=='LinRBF-KAN': p=torch.cat([p,x.unsqueeze(-1)],-1)
            x=p.flatten(1)
        return self.last(torch.nn.functional.gelu(self.first(x)))
@torch.no_grad()
def evaluate(m,x,y):
    m.eval(); logits=torch.cat([m(a) for a in x.split(BATCH)]); p=logits.softmax(-1); conf,pred=p.max(-1); ok=pred.eq(y); ece=0.
    for i in range(10):
        mask=(conf>=i/10)&(conf<(i+1)/10 if i<9 else conf<=1)
        if mask.any(): ece+=float(mask.float().mean()*(ok[mask].float().mean()-conf[mask].mean()).abs())
    return dict(acc=float(ok.float().mean()),macro_f1=float(f1_score(y.numpy(),pred.numpy(),average='macro',zero_division=0)),nll=float(nn.functional.cross_entropy(logits,y)),ece=ece)
def run(out):
    out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    meta=dict(seeds=SEEDS,methods=METHODS,tasks=TASKS,epochs=EPOCHS,batch=BATCH,lr=LR,width=WIDTH,k=K,torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,python=platform.python_version(),machine=platform.machine(),threads=1)
    try: meta['cpu']=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
    except Exception: meta['cpu']='unknown'
    (out/'config.json').write_text(json.dumps(meta,indent=2)); rows=[]; curves=[]; runs=[]; ck=[]
    for task in TASKS:
        for seed in SEEDS:
            sets,nclass=dataset(task,seed); (xt,yt),(xv,yv),(xs,ys)=sets; tx,ty,vx,vy=map(torch.from_numpy,[xt,yt,xv,yv]); sy=torch.from_numpy(ys)
            tests={s:torch.from_numpy(corrupt(xs,s,seed)) for s in SHIFTS}
            for method in np.random.default_rng(seed).permutation(METHODS):
                method=str(method); torch.manual_seed(seed); m=Model(method,nclass); opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=1e-4); gen=torch.Generator().manual_seed(seed+2000); elapsed=0.; best=-1.; bestep=0; state=None
                for ep in range(1,EPOCHS+1):
                    m.train(); t=time.perf_counter()
                    for ix in torch.randperm(len(tx),generator=gen).split(BATCH):
                        opt.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(m(tx[ix]),ty[ix]); loss.backward(); opt.step()
                    elapsed+=time.perf_counter()-t; val=evaluate(m,vx,vy)
                    curves.append(dict(task=task,seed=seed,method=method,epoch=ep,train_s=elapsed,val_acc=val['acc'],val_nll=val['nll']))
                    if val['acc']>best: best=val['acc']; bestep=ep; state={k:v.detach().clone() for k,v in m.state_dict().items()}
                    if ep%5==0: ck.append(dict(task=task,seed=seed,method=method,epoch=ep,train_s=elapsed,**evaluate(m,tests['clean'],sy)))
                m.load_state_dict(state); m.eval()
                with torch.no_grad():
                    sample=tests['clean'][:128]; [m(sample) for _ in range(5)]; t=time.perf_counter(); [m(sample) for _ in range(100)]; latency=(time.perf_counter()-t)*10
                runs.append(dict(task=task,seed=seed,method=method,params=sum(p.numel() for p in m.parameters()),train_s=elapsed,latency_ms=latency,best_epoch=bestep,val_acc=best))
                for s,x in tests.items(): rows.append(dict(task=task,seed=seed,method=method,shift=s,**evaluate(m,x,sy)))
                print(task,seed,method,round(rows[-10]['acc'],4),round(elapsed,3),flush=True)
    for name,data in [('metrics',rows),('curves',curves),('runs',runs),('checkpoints',ck)]:
        with (out/f'{name}.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('results')); run(p.parse_args().out)
