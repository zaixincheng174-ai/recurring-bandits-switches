"""Tier 3 cached-feature bandits. Preserve the measured gate and any authorized exception."""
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
STREAMS=('cifar_resnet50','cifar_vit_b16','imagenetr_top20_vit_b16')
T,L,M,A,D=40000,80,5,20,33
VAL=(3401,3402)
TEST=(3501,3502,3503,3504,3505)
GATE_SEED=3301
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
    return ROOT/'features'


class Images:
    def __init__(self,ds,key,transform):
        self.ds,self.key,self.transform=ds,key,transform
    def __len__(self):return len(self.ds)
    def __getitem__(self,i):
        import io
        from PIL import Image
        r=self.ds[i][self.key]
        with Image.open(io.BytesIO(r['bytes']) if r['bytes'] is not None else r['path']) as im:
            return self.transform(im.convert('RGB'))


def split_indices(n,cifar):
    rng=np.random.default_rng(31009)
    if not cifar:
        warm,fit,probe,stream=np.split(rng.permutation(n),[15*n//100,35*n//100,n//2])
        return warm,fit,stream,probe
    train=rng.permutation(50000)
    return train[:5000],train[5000:17000],np.r_[train[17000:],np.arange(50000,n)],np.arange(50000,n)


def prepare():
    import torch
    from torch.utils.data import DataLoader
    import torchvision
    from torchvision import models
    from datasets import load_dataset,concatenate_datasets,Image
    from huggingface_hub import HfApi
    assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
    features_dir().mkdir(exist_ok=True)
    print('environment',torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0),flush=True)
    for dsname in ('cifar','imagenetr'):
        names=STREAMS[:2] if dsname=='cifar' else STREAMS[2:]
        if all((features_dir()/f'{n}.npz').exists() for n in names):continue
        cifar=dsname=='cifar';repo='uoft-cs/cifar100' if cifar else 'axiong/imagenet-r'
        rev=HfApi().dataset_info(repo).sha if cifar else '762a23f169e080bef0be7c9d96bf73a126cbb660'
        ds=load_dataset(repo,revision=rev)
        if cifar:
            assert (len(ds['train']),len(ds['test']))==(50000,10000)
            dataset=concatenate_datasets([ds['train'],ds['test']]);key='img'
            labels=np.asarray(dataset['coarse_label'],dtype=int);mapping=[];source={}
        else:
            dataset=ds['test'];key='image'
            assert len(dataset)==30000
            source_wnids=np.asarray(dataset['wnid'],dtype=str)
            wnids,counts=np.unique(source_wnids,return_counts=True)
            assert len(wnids)==200
            top=np.lexsort((wnids,-counts))[:A]
            mapping=wnids[top]
            source_rows=np.flatnonzero(np.isin(source_wnids,mapping))
            class_index={w:i for i,w in enumerate(mapping)}
            labels=np.array([class_index[w] for w in source_wnids[source_rows]])
            dataset=dataset.select(source_rows.tolist())
            source=dict(source_wnids=source_wnids,source_rows=source_rows,class_counts=counts[top])
        assert np.array_equal(np.unique(labels),np.arange(A))
        dataset=dataset.select_columns([key]).cast_column(key,Image(decode=False))
        warm,fit,stream,probe=split_indices(len(labels),cifar)
        for name in names:
            output=features_dir()/f'{name}.npz'
            if output.exists():continue
            start=time.monotonic()
            if 'resnet' in name:
                weights=models.ResNet50_Weights.IMAGENET1K_V2
                model=models.resnet50(weights=weights);model.fc=torch.nn.Identity()
            else:
                weights=models.ViT_B_16_Weights.IMAGENET1K_V1
                model=models.vit_b_16(weights=weights);model.heads=torch.nn.Identity()
            model=model.eval().cuda()
            loader=DataLoader(Images(dataset,key,weights.transforms()),batch_size=96,num_workers=4,
                              pin_memory=True,shuffle=False,prefetch_factor=2)
            reps=[]
            with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
                for batch in loader:reps.append(model(batch.cuda(non_blocking=True)).float().cpu().numpy())
            raw=np.concatenate(reps);del reps,model
            # Use only warm-up images for mean and principal directions.
            from scipy.linalg import svd
            src=raw[warm].astype(np.float64);center=src.mean(0);src-=center
            _,sing,basis=svd(src,full_matrices=False,lapack_driver='gesdd',check_finite=True)
            basis=basis[:32]
            p=(raw-center)@basis.T;p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1.e-12)
            x=np.c_[p,np.ones(len(p))].astype('float32')
            np.savez_compressed(output,x=x,y=labels.astype('uint8'),warm=warm,fit=fit,stream=stream,probe=probe,
                center=center,basis=basis,singular=sing[:32],warm_raw=raw[warm],wnids=np.array(mapping),
                revision=rev,repo=repo,weights=str(weights),preparation_seconds=time.monotonic()-start,**source)
            print('cached',name,x.shape,'seconds',round(time.monotonic()-start,1),flush=True)


@functools.lru_cache(maxsize=3)
def data(name):
    with np.load(features_dir()/f'{name}.npz',allow_pickle=False) as f:
        return {k:f[k] for k in ('x','y','warm','fit','stream','probe','revision','weights','preparation_seconds')}


def probes(ds):
    import torch
    from torch import nn
    torch.manual_seed(317);torch.cuda.manual_seed_all(317)
    x=torch.tensor(ds['x'],device='cuda');y=torch.tensor(ds['y'].astype('int64'),device='cuda')
    out={};preds={}
    for typ in ('linear','mlp'):
        model=(nn.Linear(D,A) if typ=='linear' else nn.Sequential(nn.Linear(D,128),nn.ReLU(),nn.Linear(128,A))).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.005 if typ=='linear' else .002,weight_decay=.001)
        train=torch.tensor(ds['fit'],device='cuda')
        for epoch in range(100):
            for ids in train[torch.randperm(len(train),device='cuda')].split(512):
                loss=nn.functional.cross_entropy(model(x[ids]),y[ids]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():pred=model(x[ds['probe']]).argmax(1).cpu().numpy()
        ref=ds['y'][ds['probe']];out[typ]=float(np.mean(pred==ref))
        preds[typ]=pack(pred)
    return dict(**out,predictions=preds,probe_n=len(ds['probe']),fit_n=len(ds['fit']),warm_n=len(ds['warm']),
                stream_pool=len(ds['stream']),weights=str(ds['weights']),revision=str(ds['revision']),
                extraction_seconds=float(ds['preparation_seconds']))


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
    lib.start.argtypes=[ct.c_int]*4+[ct.c_double]*2+[ct.c_uint,ct.c_void_p];lib.start.restype=ct.c_void_p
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


def native_run(name,x,gold,coins,seed,rr,nn,cap,oracle):
    kind={'SW-LinUCB':0,'GLR-LinUCB':1,'MASTER-LinUCB':2,'DyClu':3,'Known-Library-Oracle-LinTS':5}.get(name,4)
    lib=native()
    ptr=lib.start(kind,len(x),L,cap,rr,nn,seed+971,oracle.ctypes.data if kind==5 else None)
    aa=np.empty(len(x),np.uint8);yy=np.empty_like(aa);xp=x.ctypes.data;stride=x.strides[0]
    for t in range(len(x)):
        a=lib.choose(ptr,xp+t*stride);aa[t]=a
        y=int(coins[t,a] < (.85 if a==gold[t] else .10));yy[t]=y;lib.observe(ptr,y)
    stats=np.zeros(9,np.int32);lib.finish(ptr,stats.ctypes.data)
    assert stats[0]==len(x)
    diag=dict(zip(('steps','promotions','evictions','late_promotions','late_evictions','library_size','resets','merges','instances'),map(int,stats)))
    if kind!=4:
        for key in ('promotions','evictions','late_promotions','late_evictions','library_size'):diag[key]=None
    return aa,yy,diag


def neural_run(x,gold,coins,seed,rr,nn,cap):
    import torch
    device='cuda'
    xs=torch.as_tensor(x,dtype=torch.float32,device=device)
    gen=torch.Generator(device=device).manual_seed(seed+971)
    rng=np.random.default_rng([seed,971]);H=64
    hidden=torch.randn((H,D),device=device,generator=gen)*(2/D)**.5
    w=torch.zeros((cap+1,A,H),device=device)
    eye=torch.eye(H,device=device);P=eye.expand(cap+1,A,H,H).clone()
    p=np.zeros(cap);p[0]=1.;pn=0.;K=1;n=0
    born=evicted=late_b=late_e=0;aa=np.empty(len(x),np.uint8);yy=np.empty_like(aa)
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
            if pn>=.60 and n>=8:
                j=K
                if K==cap:j=int(p.argmin());pn+=p[j];evicted+=1;late_e+=t>=len(x)//2
                else:K+=1
                P[j].copy_(P[cap]);w[j].copy_(w[cap]);P[cap].copy_(eye.expand(A,H,H));w[cap].zero_()
                p[j]=pn;pn=0.;n=0;born+=1;late_b+=t>=len(x)//2
    torch.cuda.synchronize()
    assert bool(torch.isfinite(hidden).all() & torch.isfinite(w).all() & torch.isfinite(P).all())
    return aa,yy,dict(steps=len(x),promotions=born,evictions=evicted,late_promotions=late_b,
                      late_evictions=late_e,library_size=K,resets=None,merges=None,instances=None)


def rates(method,gamma):
    if method=='Online-LinTS':return L/T,L/T
    if method=='Tuned-Single-LinTS':return gamma,gamma
    return L/T,M/T


@functools.lru_cache(maxsize=1)
def shared(name,mode,seed):
    ds=data(name);ids,r,best,coins=trajectory(ds,mode,seed)
    return np.ascontiguousarray(ds['x'][ids],dtype=float),r,best,coins,oracle_weights(ds)


def run(name,mode,seed,method,rec,nov,capacity):
    x,r,gold,coins,oracle=shared(name,mode,seed)
    start=time.monotonic()
    if method=='Two-Rate-NeuralTS':
        actions,rewards,d=neural_run(x,gold,coins,seed,rec,nov,capacity)
    else:actions,rewards,d=native_run(method,x,gold,coins,seed,rec,nov,capacity,oracle)
    hit=actions==gold
    return dict(seed=seed,method=method,rec=rec,nov=nov,capacity=capacity,seconds=time.monotonic()-start,
                actions=pack(actions),rewards=pack(rewards),regret=.75*int((~hit).sum()),
                late_regret=.75*int((~hit[T//2:]).sum()),accuracy=float(hit.mean()),reward=float(rewards.mean()),
                diagnostics=d)


def tune(name,mode):
    rows={str(g):[] for g in GRID}
    for seed in VAL:
        for g in GRID:rows[str(g)].append(run(name,mode,seed,METHODS[5],g/T,g/T,8))
    best=min(GRID,key=lambda g:np.mean([r['regret'] for r in rows[str(g)]]))
    return dict(gamma_times_T=best,rows=rows,seeds=list(VAL))


def gate(args):
    import torch
    start=time.monotonic()
    assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
    gatefile='results_t3_gate0.json'
    g=dict(status='in_progress',started=clock(),horizon=T,switches=L,hardware=torch.cuda.get_device_name(0),
           torch_version=torch.__version__,test_seeds=TEST,validation_seeds=VAL,seed=GATE_SEED,
           hour_rate=args.hour_rate,projected_cost_cap=args.projection_usd,wall_cap_seconds=3600,
           thresholds=dict(linear=.50,mlp=.60,flip=1.),probe={},permutations=PERM.tolist(),
           flip_matrix=(PERM[:,None]!=PERM[None,:]).mean(2).tolist(),bench={})
    save(gatefile,g)
    for n in STREAMS:
        g['probe'][n]=probes(data(n));save(gatefile,g)
        print('probe',n,*[g['probe'][n][k] for k in ('linear','mlp')],flush=True)
    name=STREAMS[1];mode='open'
    g['calibration']=tune(name,mode);gval=g['calibration']['gamma_times_T']/T
    for i,method in enumerate(METHODS):
        rec,nov=rates(method,gval);row=run(name,mode,GATE_SEED,method,rec,nov,8)
        g['bench'][method]=row;save(gatefile,g)
        print('gate benchmark',method,round(row['seconds'],3),'s',flush=True)
    # Serial estimate includes all launches plus validation, ablations and a 25% margin.
    # C=16 costs at most twice the C=8 state updates in this linear implementation.
    times={k:v['seconds'] for k,v in g['bench'].items()}
    main=len(STREAMS)*2*len(TEST)*sum(times.values())
    validation=6*len(VAL)*len(GRID)*times[METHODS[5]]
    ablation=len(TEST)*(9*times[METHODS[6]]+4*(times[METHODS[5]]+times[METHODS[6]]))
    now=time.monotonic()-start
    pre=(sum(g['probe'][s]['extraction_seconds'] for s in STREAMS)+now if args.run_start is None
         else max(now,time.time()-args.run_start))
    estimate=1.25*(main+validation+ablation)
    g.update(checks=dict(probe=all(z['linear']>=.50 and z['mlp']>=.60 for z in g['probe'].values()),
                         flip=bool(np.all(np.array(g['flip_matrix'])[~np.eye(M,dtype=bool)]==1)),
                         runtime=estimate<=3600,cost=estimate/3600*args.hour_rate<=args.projection_usd),
             projection=dict(elapsed=pre,main=main,validation=validation,ablations=ablation,
                 seconds=estimate,usd=estimate/3600*args.hour_rate,margin=1.25,
                 total_with_gate_seconds=pre+estimate,total_with_gate_usd=(pre+estimate)*args.hour_rate/3600),
             completed=clock(),seconds=now)
    g['status']='PASS' if all(g['checks'].values()) else 'STOP'
    save(gatefile,g)
    if g['status']=='STOP':
        for fname in ('results_t3_contextual.json','results_t3_ablations.json'):
            save(fname,dict(status='not_run_gate0',checks=g['checks'],heldout_trajectories=0,cases={}))
    print('GATE',g['status'],g['checks'],g['projection'],flush=True)


def bootstrap_regret(rows, reference, draws):
    totals=np.array([r['regret'] for r in rows],dtype=float)
    paired=totals-np.array([r['regret'] for r in reference],dtype=float)
    assert [r['seed'] for r in rows]==[r['seed'] for r in reference]==list(TEST)
    return dict(mean=float(totals.mean()),sd=float(totals.std(ddof=1)),
                ci95=np.percentile(totals[draws].mean(1),[2.5,97.5]).tolist(),
                paired_mean=float(paired.mean()),paired_ci95=np.percentile(paired[draws].mean(1),[2.5,97.5]).tolist())


def heldout_job(name,mode,seed,gamma):
    rows={}
    for method in METHODS:
        rec,nov=rates(method,gamma)
        rows[method]=run(name,mode,seed,method,rec,nov,8)
    return rows


def main_runs(allow_mlp_miss=False):
    g=read('results_t3_gate0.json')
    if allow_mlp_miss:
        assert g['status']=='STOP' and g['checks']==dict(probe=False,flip=True,runtime=True,cost=True)
        assert all(g['probe'][s]['linear']>=.5 for s in STREAMS)
        assert all(g['probe'][s]['mlp']>=.6 for s in STREAMS[:2])
        top=g['probe'][STREAMS[2]]
        assert top['probe_n']==916 and round(top['mlp']*916)==531 and round(top['linear']*916)==485
        save('gate_override.json',dict(recorded=clock(),gate='STOP',stream=STREAMS[2],waived='mlp >= 0.60',
             observed_mlp=top['mlp'],source='Explicit user authorization after the top-20 gate and before held-out evaluation'))
    else:
        assert g['status']=='PASS' and all(g['checks'].values())
    cases={};abl={};tuning={}
    settings=[(n,mode) for n in STREAMS for mode in ('closed','open')]
    native()
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        jobs={}
        for n,mode in settings:
            tag=n+'/'+mode
            if (n,mode)==(STREAMS[1],'open'):tuning[tag]=g['calibration']
            else:jobs[pool.submit(tune,n,mode)]=tag
        for f in as_completed(jobs):
            tuning[jobs[f]]=f.result()
        save('validation_lock.json',dict(locked=clock(),seeds=VAL,cases=tuning))
        print(clock(),'validation locked',flush=True)
        jobs={}
        for n,mode in settings:
            tag=n+'/'+mode;cases[tag]={m:[None]*len(TEST) for m in METHODS}
            for i,seed in enumerate(TEST):
                jobs[pool.submit(heldout_job,n,mode,seed,tuning[tag]['gamma_times_T']/T)]=(tag,i)
        for f in as_completed(jobs):
            tag,i=jobs[f]
            for m,row in f.result().items():cases[tag][m][i]=row
            save('results_t3_contextual.json',dict(status='running',seeds=TEST,cases=cases))
            print(clock(),'finished',tag,TEST[i],flush=True)
    tag=STREAMS[1]+'/open';gg=tuning[tag]['gamma_times_T']/T
    for seed in TEST:
        cache={};i=TEST.index(seed)
        for m in (METHODS[5],METHODS[6]):
            r,v=rates(m,gg);cache[r,v,8]=cases[tag][m][i]
        specs=[(f'budget/{b:g}/{c:g}',METHODS[6],b*L/T,c*M/T,8) for b in (.25,1,4) for c in (.5,1,2)]
        specs.extend((f'capacity/{cap}/{m}',m,*rates(m,gg),cap) for cap in (5,8,16) for m in (METHODS[5],METHODS[6]))
        for k,m,r,v,c in specs:
            if (r,v,c) not in cache:cache[r,v,c]=run(STREAMS[1],'open',seed,m,r,v,c)
            abl.setdefault(k,[]).append(cache[r,v,c])
    draws=np.random.default_rng(5191).integers(len(TEST),size=(10000,len(TEST)))
    meta=dict(bootstrap_seed=5191,bootstrap_draws=len(draws),paired_difference='listed policy minus nominal Two-Rate-LinTS',
              original_gate=g['status'],imagenetr_mlp_override=allow_mlp_miss)
    main_stats={key:{m:bootstrap_regret(rows,group[METHODS[6]],draws) for m,rows in group.items()}
                for key,group in cases.items()}
    ab_stats={key:bootstrap_regret(rows,cases[tag][METHODS[6]],draws) for key,rows in abl.items()}
    save('results_t3_ablations.json',dict(status='complete',setting=tag,cases=abl,seeds=TEST,regret_statistics=ab_stats,**meta))
    save('results_t3_contextual.json',dict(status='complete',seeds=TEST,cases=cases,regret_statistics=main_stats,**meta))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['prepare','gate','main'])
    parser.add_argument('--hour-rate',type=float,default=.59)
    parser.add_argument('--projection-usd',type=float,default=.59)
    parser.add_argument('--run-start',type=float)
    parser.add_argument('--accept-top20-mlp-miss',action='store_true')
    opt=parser.parse_args()
    if opt.phase=='prepare':prepare()
    elif opt.phase=='gate':gate(opt)
    else:main_runs(opt.accept_top20_mlp_miss)

