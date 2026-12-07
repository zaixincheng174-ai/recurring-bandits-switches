"""Tier 3B paired contextual-bandit promotion-floor experiment using fixed CIFAR feature caches."""
import argparse
import base64
import ctypes as ct
import functools
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT=Path(__file__).resolve().parent
STREAMS=('cifar_resnet50','cifar_vit_b16')
T,L,M,A,D=100000,100,5,20,33
VAL=(4401,4402)
TEST=(4501,4502,4503,4504,4505)
FLOOR=4*D
GRID=(.25*M,.5*M,M,math.sqrt(M*L),.5*L,L,2*L)
METHODS=('SW-LinUCB','GLR-LinUCB','MASTER-LinUCB','DyClu','Online-LinTS','Tuned-Single-LinTS','Two-Rate-LinTS','Two-Rate-NeuralTS','Known-Library-Oracle-LinTS')
# All five permutations have no fixed points and differ on every class.
PERM=(np.arange(A)[None,:]+1+4*np.arange(M)[:,None])%A


def save(name,obj):
    path=ROOT/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':')))
    tmp.replace(path)


def read(name):
    return json.loads((ROOT/name).read_text())


def pack(x):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(x,dtype=np.uint8).tobytes(),6)).decode()


def unpack(s):
    return np.frombuffer(zlib.decompress(base64.b64decode(s)),np.uint8)


def clock():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())


def features_dir():
    local=ROOT/'features'
    return local if local.is_dir() else ROOT.parent/'tier3'/'features'


@functools.lru_cache(maxsize=3)
def data(name):
    with np.load(features_dir()/f'{name}.npz',allow_pickle=False) as f:
        return {k:f[k] for k in ('x','y','warm','fit','stream','probe','revision','weights','preparation_seconds')}


def trajectory(ds,mode,seed,horizon=T,switches=L):
    rng=np.random.default_rng([32011,seed,switches])
    split=switches//2
    def dwell(total,k):
        w=rng.gamma(3.,1.,k);q=(total-k)*w/w.sum();v=q.astype(int)+1
        v[np.argsort(-(q-np.floor(q)))[:total-v.sum()]]+=1
        return v
    d=np.r_[dwell(horizon//2,split),dwell(horizon-horizon//2,switches+1-split)]
    perm=rng.permutation(M)
    while True:
        seq=[]
        for i in range(len(d)):
            available=perm
            if mode=='open':
                if i<split:available=perm[:-2]
                elif i==split:available=perm[-2:]
            if i:available=available[available!=seq[-1]]
            seq.append(int(rng.choice(available)))
        if mode=='closed' and min(np.bincount(seq,minlength=M))>=2:break
        if mode=='open' and np.bincount(seq[:split],minlength=M)[perm[:-2]].min()>=2 and np.bincount(seq[split:],minlength=M).min()>=2:break
    r=np.repeat(seq,d);rngx=np.random.default_rng([32511,seed])
    ids=np.concatenate([rngx.permutation(ds['stream']) for _ in range(math.ceil(horizon/len(ds['stream'])))])[:horizon]
    coins=np.random.default_rng([31771,seed]).random((horizon,A),dtype=np.float32)
    gold=PERM[r,ds['y'][ids]]
    return ids,r,gold,coins


@functools.lru_cache(maxsize=1)
def native():
    source=ROOT/'contextual_policies.cpp';binary=ROOT/f'contextual_policies.{sys.platform}.so'
    if not binary.exists() or source.stat().st_mtime>binary.stat().st_mtime:
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(source),'-o',str(binary)],check=True)
    lib=ct.CDLL(str(binary))
    lib.start.argtypes=[ct.c_int]*5+[ct.c_double]*2+[ct.c_uint,ct.c_void_p];lib.start.restype=ct.c_void_p
    lib.choose.argtypes=[ct.c_void_p,ct.c_void_p];lib.choose.restype=ct.c_int
    lib.observe.argtypes=[ct.c_void_p,ct.c_int];lib.observe.restype=None
    lib.finish.argtypes=[ct.c_void_p,ct.c_void_p];lib.finish.restype=None
    return lib


def oracle_weights(ds):
    xs=ds['x'][ds['fit']].astype(float)
    y=ds['y'][ds['fit']]
    targets=.10+.75*np.eye(A)[y]-.14
    w=np.linalg.solve(np.eye(D)+xs.T@xs,xs.T@targets).T
    weights=np.empty((M,A,D))
    for j in range(M):weights[j,PERM[j]]=w
    return weights


def native_run(name,x,gold,coins,seed,rr,nn,cap,oracle,min_obs):
    kind={'SW-LinUCB':0,'GLR-LinUCB':1,'MASTER-LinUCB':2,'DyClu':3,'Known-Library-Oracle-LinTS':5}.get(name,4)
    lib=native()
    ptr=lib.start(kind,len(x),L,cap,min_obs,rr,nn,seed+971,oracle.ctypes.data if kind==5 else None)
    aa=np.empty(len(x),np.uint8);yy=np.empty_like(aa);xp=x.ctypes.data;stride=x.strides[0]
    for t in range(len(x)):
        a=lib.choose(ptr,xp+t*stride);aa[t]=a
        y=int(coins[t,a] < (.85 if a==gold[t] else .10));yy[t]=y;lib.observe(ptr,y)
    stats=np.zeros(12,np.int32);lib.finish(ptr,stats.ctypes.data)
    assert stats[0]==len(x)
    diag=dict(zip(('steps','promotions','evictions','late_promotions','late_evictions','library_size','resets','merges','instances','min_promoted_obs','max_promoted_obs','sw_window'),map(int,stats)))
    if kind!=4:
        for key in ('promotions','evictions','late_promotions','late_evictions','library_size'):diag[key]=None
    return aa,yy,diag


def neural_run(x,gold,coins,seed,rr,nn,cap,min_obs):
    import torch
    device='cuda'
    xs=torch.as_tensor(x,dtype=torch.float32,device=device)
    gen=torch.Generator(device=device).manual_seed(seed+971)
    rng=np.random.default_rng([seed,971]);H=64
    hidden=torch.randn((H,D),device=device,generator=gen)*(2/D)**.5
    w=torch.zeros((cap+1,A,H),device=device)
    eye=torch.eye(H,device=device);P=eye.expand(cap+1,A,H,H).clone()
    p=np.zeros(cap);p[0]=1.;pn=0.;K=1;n=0
    lo=hi=0;born=evicted=late_b=late_e=0;aa=np.empty(len(x),np.uint8);yy=np.empty_like(aa)
    with torch.inference_mode():
        for t,xx in enumerate(xs.unbind()):
            stay=1-rr-nn;new=stay*pn+nn;p[:K]=stay*p[:K]+rr/K
            if rng.random()<nn/new:
                if n:w[cap].zero_();P[cap].copy_(eye.expand(A,H,H))
                n=0
            slot=int(np.searchsorted(np.cumsum(p[:K]),rng.random()));slot=cap if slot>=K else slot
            h=(hidden@xx).relu()
            means=.14+w[slot]@h
            sig=(torch.mv(P[slot].reshape(A*H,H),h).reshape(A,H)@h).clamp_min(0).sqrt()
            a=int((means+.4*sig*torch.randn(A,device=device,generator=gen)).argmax().item())
            # The environment emits one chosen-arm bit. Posterior and hidden-layer steps receive only that bit.
            y=int(coins[t,a]<(.85 if a==gold[t] else .10));aa[t]=a;yy[t]=y
            pred=.14+w[:,a]@h
            m=pred.clamp(.015,.985).cpu().numpy()
            like=m if y else 1-m
            p[:K]*=like[:K];pn=new*float(like[cap]);total=p[:K].sum()+pn
            p[:K]/=total;pn/=total
            credit=torch.as_tensor(np.r_[p,1.],device=device,dtype=torch.float32)
            mixture=torch.as_tensor(np.r_[p,pn],device=device,dtype=torch.float32)
            residual=y-pred
            dh=((mixture*residual)@w[:,a])*(h>0)
            hidden.add_(.01*torch.outer(dh,xx))
            v=(P[:,a]@h);factor=credit/(1+credit*(v@h))
            P[:,a]-=factor[:,None,None]*v[:,:,None]*v[:,None,:]
            w[:,a]+=(factor*residual)[:,None]*v;n+=1
            if pn>=.60 and n>=min_obs:
                lo=min(lo,n) if born else n;hi=max(hi,n)
                j=K
                if K==cap:j=int(p.argmin());pn+=p[j];evicted+=1;late_e+=t>=len(x)//2
                else:K+=1
                P[j].copy_(P[cap]);w[j].copy_(w[cap]);P[cap].copy_(eye.expand(A,H,H));w[cap].zero_()
                p[j]=pn;pn=0.;n=0;born+=1;late_b+=t>=len(x)//2
    torch.cuda.synchronize()
    assert bool(torch.isfinite(hidden).all() & torch.isfinite(w).all() & torch.isfinite(P).all())
    return aa,yy,dict(steps=len(x),promotions=born,evictions=evicted,late_promotions=late_b,
                      late_evictions=late_e,library_size=K,resets=None,merges=None,instances=None,min_promoted_obs=lo,max_promoted_obs=hi,sw_window=None)


def rates(method,gamma):
    if method=='Online-LinTS':return L/T,L/T
    if method=='Tuned-Single-LinTS':return gamma,gamma
    return L/T,M/T


@functools.lru_cache(maxsize=1)
def shared(name,mode,seed):
    ds=data(name);ids,r,best,coins=trajectory(ds,mode,seed)
    return np.ascontiguousarray(ds['x'][ids],dtype=float),r,best,coins,oracle_weights(ds)


def run(name,mode,seed,method,rec,nov,capacity,min_obs=FLOOR):
    x,r,gold,coins,oracle=shared(name,mode,seed)
    start=time.monotonic()
    if method=='Two-Rate-NeuralTS':
        actions,rewards,d=neural_run(x,gold,coins,seed,rec,nov,capacity,min_obs)
    else:actions,rewards,d=native_run(method,x,gold,coins,seed,rec,nov,capacity,oracle,min_obs)
    hit=actions==gold
    return dict(seed=seed,method=method,rec=rec,nov=nov,capacity=capacity,seconds=time.monotonic()-start,
                min_obs=min_obs if method in METHODS[4:8] else None,actions=pack(actions),rewards=pack(rewards),regret=.75*int((~hit).sum()),
                late_regret=.75*int((~hit[T//2:]).sum()),accuracy=float(hit.mean()),late_accuracy=float(hit[T//2:].mean()),reward=float(rewards.mean()),late_reward=float(rewards[T//2:].mean()),
                diagnostics=d)


def tune(name,mode):
    rows={str(g):[] for g in GRID}
    for seed in VAL:
        for g in GRID:rows[str(g)].append(run(name,mode,seed,METHODS[5],g/T,g/T,8))
    best=min(GRID,key=lambda g:np.mean([r['regret'] for r in rows[str(g)]]))
    return dict(gamma_times_T=best,rows=rows,seeds=list(VAL))



def evaluation(name,mode,seed,gamma):
    def measure(method,floor):
        rec,nov=rates(method,gamma)
        return run(name,mode,seed,method,rec,nov,8,floor)
    main={m:measure(m,FLOOR) for m in METHODS}
    control={m:measure(m,8) for m in METHODS[4:8]} if (name,mode)==('cifar_vit_b16','open') else {}
    return main,control


def main():
    settings=[(name,mode) for name in STREAMS for mode in ('closed','open')]
    native()
    tuning={};cells={};low={m:[None]*len(TEST) for m in METHODS[4:8]}
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        jobs={pool.submit(tune,n,m):f'{n}/{m}' for n,m in settings}
        for future in as_completed(jobs):
            tag=jobs[future];tuning[tag]=future.result()
        locked=clock()
        save('validation_lock.json',dict(locked=locked,validation_seeds=VAL,test_seeds=TEST,
             floor=FLOOR,grid_times_T=GRID,cases=tuning))
        print(locked,'validation locked',flush=True)
        jobs={}
        for n,mode in settings:
            tag=f'{n}/{mode}';gamma=tuning[tag]['gamma_times_T']/T
            cells[tag]={m:[None]*len(TEST) for m in METHODS}
            for i,seed in enumerate(TEST):
                jobs[pool.submit(evaluation,n,mode,seed,gamma)]=(tag,i)
        for future in as_completed(jobs):
            tag,i=jobs[future];main_rows,control=future.result()
            for m,row in main_rows.items():cells[tag][m][i]=row
            for m,row in control.items():low[m][i]=row
            save('results_t3b_contextual.json',dict(status='running',cases=cells,floor8=low))
            print(clock(),'completed',tag,TEST[i],flush=True)
    tag='cifar_vit_b16/open'
    save('results_t3b_contextual.json',dict(status='complete',horizon=T,switches=L,
        main_floor=FLOOR,capacity=8,sw_window=math.ceil(math.sqrt(A*D*T/L)),
        validation_seeds=VAL,heldout_seeds=TEST,validation_locked=locked,tuning=tuning,
        cases=cells,ablation=dict(setting=tag,controlled='only min_obs changes, hazards locked at floor 132',
        floor8=low,floor132={m:cells[tag][m] for m in METHODS[4:8]}),
        bootstrap_seed=5191,bootstrap_draws=10000))


def smoke():
    name,mode=STREAMS[1],'open'
    x,r,best,coins,oracle=shared(name,mode,4301)
    assert x.shape==(T,D) and np.count_nonzero(np.diff(r))==L
    for method in METHODS:
        for floor in ((8,FLOOR) if method in METHODS[4:8] else (FLOOR,)):
            rec,nov=rates(method,M/T)
            args=(x[:4096],best[:4096],coins[:4096],4301,rec,nov,8)
            if method==METHODS[7]:actions,rewards,diag=neural_run(*args,floor)
            else:actions,rewards,diag=native_run(method,*args,oracle,floor)
            expected=coins[np.arange(4096),actions]<np.where(actions==best[:4096],.85,.1)
            assert np.array_equal(rewards,expected) and diag['steps']==4096
            if method in METHODS[4:8] and diag['promotions']:assert diag['min_promoted_obs']>=floor
    print('PASS paired-reward smoke: 9 policies; both promotion floors in all four library policies',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true')
    if p.parse_args().smoke:smoke()
    else:main()
