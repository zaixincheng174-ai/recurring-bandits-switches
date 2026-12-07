"""Tier 2 real reward tables, validation-locked bandit runs and paired seed bootstrap."""
import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'tier1'))
import exp_tier1_theory as t1
old=t1.old;stress=t1.stress
TEST_SEEDS=tuple(range(1101,1111))
VALID_SEEDS=(2101,2102,2103)
SINGLE_GRID=('0.25M','0.5M','M','sqrt(ML)','0.5L','L','2L')
MULT=(.5,1.,2.)
TWO_GRID=tuple(itertools.product(MULT,repeat=2))
MATCHED=tuple(v for v in TWO_GRID if v not in ((.5,2.),(2.,.5)))
DEFAULT='Online-mTS';SINGLE='Tuned-single-mTS';TWO='Two-rate-mTS'
TUNED='Tuned-two-mTS-matched7';NINE='Tuned-two-mTS-full9'


def lloyd(x,M):
    rng=np.random.default_rng(1729);sq=(x*x).sum(1);best=None
    for start in range(5):
        c=[x[rng.integers(len(x))].copy()];nearest=((x-c[0])**2).sum(1)
        for _ in range(1,M):
            c.append(x[rng.choice(len(x),p=nearest/nearest.sum())].copy())
            nearest=np.minimum(nearest,((x-c[-1])**2).sum(1))
        c=np.stack(c);previous=None
        for it in range(300):
            dist=sq[:,None]+(c*c).sum(1)-2*x@c.T
            label=dist.argmin(1)
            if previous is not None and np.array_equal(label,previous):break
            assert np.bincount(label,minlength=M).min()>0
            previous=label;c=np.stack([x[label==g].mean(0) for g in range(M)])
        else:raise RuntimeError('k-means did not converge')
        inertia=float(((x-c[label])**2).sum())
        if best is None or inertia<best[0]:best=(inertia,label,c,start,it+1)
    inertia,label,c,start,it=best;perm=np.argsort(c.mean(1),kind='stable')
    return np.argsort(perm)[label],dict(seed=1729,starts=5,chosen_start=start,iterations=it,
                inertia=inertia,centers=c[perm].tolist())


def make_tables(x,engaged,observed,itemids,userids,configs):
    out={}
    for M in (5,8):
        lab,km=lloyd(x,M)
        n=np.stack([observed[lab==i].sum(0) for i in range(M)]).astype(int)
        s=np.stack([engaged[lab==i].sum(0) for i in range(M)]).astype(int)
        assert np.all(n>0) and np.all((s>=0)&(s<=n))
        mu=s/n;di={}
        for A in (configs if M==5 else [100]):
            p=mu[:,:A];opt=p.argmax(1)
            ties=[np.flatnonzero(s[i,:A]*n[i,a]==s[i,a]*n[i,:A]).tolist() for i,a in enumerate(opt)]
            gaps=np.diff(np.sort(p,axis=1)[:,-2:],axis=1).ravel()
            di[str(A)]=dict(min_cell_count=int(n[:,:A].min()),optimum_ranks=opt.tolist(),
                optimum_ids=itemids[opt].tolist(),all_optimal_ids=[[int(itemids[j]) for j in arms] for arms in ties],
                distinct_optima=len(set(opt.tolist())),gaps=gaps.tolist(),
                gap_min_median_max=[float(gaps.min()),float(np.median(gaps)),float(gaps.max())])
        out[str(M)]=dict(kmeans=km,cluster_by_user=lab.tolist(),cluster_sizes=np.bincount(lab,minlength=M).tolist(),
            observations=n.tolist(),successes=s.tolist(),means=mu.tolist(),diagnostics=di)
    return dict(item_ids=itemids.tolist(),user_ids=userids.tolist(),tables=out)


def movie_table(root):
    ratings=pd.read_csv(root/'ml-20m/ml-20m/ratings.csv',usecols=['movieId','userId','rating'],
                        dtype={'movieId':'int32','userId':'int32','rating':'float32'})
    pop=ratings.groupby('movieId').size().rename('n').reset_index().sort_values(['n','movieId'],ascending=[False,True]).head(200)
    ids=pop.movieId.to_numpy();rank=np.full(int(ratings.movieId.max())+1,-1,int);rank[ids]=np.arange(200)
    a=rank[ratings.movieId.to_numpy()];j=a>=0
    u=ratings.userId.to_numpy()[j];a=a[j];y=ratings.rating.to_numpy()[j]
    people=np.flatnonzero(np.bincount(u)>=80);j=np.isin(u,people)
    ix=np.searchsorted(people,u[j]);a=a[j];y=y[j]
    x=np.full((len(people),200),np.nan);x[ix,a]=y;mask=np.isfinite(x)
    assert mask.sum()==len(y) and mask.sum(1).min()>=80 and len(ratings)==20000263
    fill=np.nanmean(x,axis=0);z=make_tables(np.where(mask,x,fill),x>=4,mask,ids,people,[10,25,50,100,200])
    titles=pd.read_csv(root/'ml-20m/ml-20m/movies.csv').set_index('movieId').title
    z.update(raw_n=len(ratings),eligible_n=len(people),observed_top_ratings=len(y),
        minimum_observed_per_user=int(mask.sum(1).min()),popularity=pop.n.tolist(),titles=titles.loc[ids].tolist(),
        clustering_only_imputation=fill.tolist())
    return z


def kuai_table(root):
    obj=pq.ParquetFile(root/'kuairec_small.parquet').read(columns=['user_key','item_id','watch_ratio','synthetic'],use_threads=False)
    users,ui=np.unique(obj['user_key'].to_numpy(),return_inverse=True)
    ids,vi=np.unique(obj['item_id'].to_numpy(),return_inverse=True)
    r=obj['watch_ratio'].cast(pa.float64()).to_numpy()
    assert len(r)==4676570 and (len(users),len(ids))==(1411,3327) and np.isfinite(r).all()
    assert not obj['synthetic'].to_numpy().any()
    n=np.bincount(ui*len(ids)+vi,minlength=len(users)*len(ids)).reshape(len(users),len(ids))
    assert n.max()==1
    complete=np.where(n.min(0)==1)[0]
    sums=np.bincount(vi,weights=r,minlength=len(ids))
    mid=sums[complete]/len(users)
    allavg=np.zeros(len(ids));allavg[complete]=mid
    var=np.bincount(vi,weights=(r-allavg[vi])**2,minlength=len(ids))[complete]/len(users)
    ranked=np.lexsort((ids[complete],-var));select=complete[ranked[:100]]
    lookup=np.full(len(ids),-1,int);lookup[select]=np.arange(100);ar=lookup[vi];keep=ar>=0
    observed=np.zeros((len(users),100),np.uint8)
    x=np.empty((len(users),100),np.bool_);x[ui[keep],ar[keep]]=r[keep]>=1.;observed[ui[keep],ar[keep]]=1
    assert observed.min()==1 and keep.sum()==141100
    z=make_tables(x.astype(float),x,observed,ids[select],users,[10,25,50,100])
    z.update(raw_n=len(r),available_users=len(users),available_videos=len(ids),complete_videos=len(complete),
        missing_pairs=int((n==0).sum()),duplicate_interactions=int((n-1).clip(0).sum()),selected_rows=int(keep.sum()),
        selection='population variance of unmodified numeric watch_ratio on complete videos; ascending video id breaks ties',
        selected_watch_ratio_variance=var[ranked[:100]].tolist(),complete_video_ids=ids[complete[ranked]].tolist(),
        complete_watch_variances=var[ranked].tolist(),selected_binary_variance=x.var(0).tolist())
    return z


def make_stream(T,L,M,seed,mode):
    rng=np.random.default_rng([seed,L,M,173]);n=L//2
    dur=np.r_[old.lengths(T//2,n,rng),old.lengths(T-T//2,L+1-n,rng)]
    perm=rng.permutation(M);gen=np.random.default_rng([seed,L,M,408,int(mode=='open')])
    while True:
        seq=[]
        for j in range(L+1):
            pool=perm if mode=='closed' or j>=n else perm[:M-2]
            if mode=='open' and j==n:pool=perm[-2:]
            if j:pool=pool[pool!=seq[-1]]
            seq.append(int(gen.choice(pool)))
        if mode=='closed' and min(np.bincount(seq,minlength=M))>=2:break
        if mode=='open' and len(set(seq[:n]))==M-2 and min(np.bincount(seq[:n],minlength=M)[perm[:-2]])>=2 and min(np.bincount(seq[n:],minlength=M))>=2:break
    return dur,np.array(seq)


def hazard(tag,M,L,T):
    return {'0.25M':.25*M,'0.5M':.5*M,'M':M,'sqrt(ML)':math.sqrt(M*L),'0.5L':.5*L,'L':L,'2L':2*L}[tag]/T


class Batch:
    def __init__(self,key,seeds):
        ds,self.M,self.A,L,self.mode=key;self.n=len(seeds);self.row=np.arange(self.n);self.T=HORIZON
        self.L=np.full(self.n,L);self.si=np.array([SEED_INDEX[s] for s in seeds])
        self.states=np.stack([PATHS[self.M,L,self.mode,s] for s in seeds],axis=1)
        self.mu=MEANS[ds,self.M][:,:self.A];self.actions=np.empty((self.T,self.n),np.uint8);self.round=0
    def pull(self,t,a):
        assert t==self.round
        self.actions[t]=a;self.round=t+1
        return (COINS[self.si,t,a]<self.mu[self.states[t],a]).astype(np.int32)


def mts(env,rec,nov,cap):
    """Tier 1 ungated filter with directly parameterized hazards and capacity."""
    N,A,T=env.n,env.A,env.T;i=env.row
    rec=np.broadcast_to(np.asarray(rec),N);nov=np.broadcast_to(np.asarray(nov),N);stay=1-rec-nov
    assert np.all(stay>0) and cap>=1
    rng=np.random.default_rng([34211,A,3]);K=np.ones(N,int);idx=np.arange(cap)
    n=np.zeros((N,cap,A));s=np.zeros_like(n);cn=np.zeros((N,A));cs=np.zeros_like(cn)
    p=np.zeros((N,cap));p[:,0]=1.;pn=np.zeros(N)
    born=np.zeros(N,int);evicted=np.zeros(N,int);late_birth=np.zeros(N,int);late_evict=np.zeros(N,int)
    for t in range(T):
        known=stay[:,None]*p+(rec/K)[:,None]*(idx<K[:,None])
        new=stay*pn+nov;carry=stay*pn/new
        cn*=carry[:,None];cs*=carry[:,None]
        j=(rng.random(N)[:,None]>np.cumsum(known,axis=1)).sum(1);unknown=j>=K;slot=np.minimum(j,K-1)
        nn=np.where(unknown[:,None],cn,n[i,slot]);ss=np.where(unknown[:,None],cs,s[i,slot])
        a=rng.beta(1+ss,1+np.maximum(0,nn-ss)).argmax(1)
        y=env.pull(t,a);mu=(1+s[i,:,a])/(2+n[i,:,a]);mn=(1+cs[i,a])/(2+cn[i,a])
        p=known*np.where(y[:,None],mu,1-mu);pn=new*np.where(y,mn,1-mn)
        den=p.sum(1)+pn;p/=den[:,None];pn/=den
        n[i,:,a]+=p;s[i,:,a]+=p*y[:,None];cn[i,a]+=1;cs[i,a]+=y
        for h in np.flatnonzero((pn>=.60)&(cn.sum(1)>=8)):
            dst=int(K[h]);born[h]+=1;late_birth[h]+=t>=T//2
            if dst==cap:
                dst=int(p[h].argmin());pn[h]+=p[h,dst];evicted[h]+=1;late_evict[h]+=t>=T//2
            else:K[h]+=1
            n[h,dst]=cn[h];s[h,dst]=cs[h];p[h,dst]=pn[h];pn[h]=0;cn[h]=0;cs[h]=0
    return [dict(final_library=int(K[h]),promotions=int(born[h]),evictions=int(evicted[h]),
            late_promotions=int(late_birth[h]),late_evictions=int(late_evict[h]),capacity=cap,
            recurrence_hazard=float(rec[h]),novelty_hazard=float(nov[h]),
            prototype_means=((1+s[h,:K[h]])/(2+n[h,:K[h]])).tolist()) for h in i]


def count_row(env,h):
    mu=env.mu;r=env.states[:,h];a=env.actions[:,h];A=env.A
    ix=r.astype(int)*A+a
    n=np.bincount(ix,minlength=mu.size).reshape(mu.shape);late=np.bincount(ix[env.T//2:],minlength=mu.size).reshape(mu.shape)
    gap=mu.max(1)[:,None]-mu
    return dict(regret=float((n*gap).sum()),late_regret=float((late*gap).sum()),state_pulls=n.tolist(),late_pulls=late.tolist())


def recovery(mu,diag):
    support=np.unique(mu.argmax(1));proto=np.array(diag['prototype_means'])
    C=np.max(abs(mu[:,None,support]-proto[None,:,support]),axis=2)
    r,c=linear_sum_assignment((C>.15)*(len(mu)+1)+C)
    return dict(support=support.tolist(),matched=int((C[r,c]<=.15).sum()),M=len(mu),
                assignments=[[int(i),int(j),float(C[i,j])] for i,j in zip(r,c)])


def cases():
    out={}
    for ds in ('movielens','kuairec'):
        AA=(10,25,50,100,200) if ds=='movielens' else (10,25,50,100)
        for M,A,L in [(5,a,200) for a in AA]+[(5,100,50),(8,100,200)]:
            for mode in ('closed','open'):
                key=(ds,M,A,L,mode);out[key]='/'.join(map(str,key))
    return out


def get_seeds(phase):
    s=VALID_SEEDS if phase=='val' else TEST_SEEDS
    return s[:1] if SMOKE else s


def tuning_options(key):
    ds,M,A,L,mode=key
    c={j:(hazard(j,M,L,HORIZON),hazard(j,M,L,HORIZON)) for j in SINGLE_GRID}
    if A==100 and L==200:c.update({f'{x:g}x/{y:g}x':(x*L/HORIZON,y*M/HORIZON) for x,y in TWO_GRID})
    return c


def test_options(key,lock):
    ds,M,A,L,mode=key;C=max(8,M)
    gg=hazard(lock['single'],M,L,HORIZON)
    def m(r,n,c=C):return ('mts',float(r),float(n),int(c))
    ans=dict()
    for method in ('GLR-klUCB','SW-UCB','MASTER-UCB','All-arm-FS','Known-M-FS','Dedup-opt-FS','Known-prototype-mTS'):
        ans['main/'+method]=(method,)
    ans['main/'+DEFAULT]=m(L/HORIZON,L/HORIZON);ans['main/'+SINGLE]=m(gg,gg)
    ans['main/'+TWO]=m(L/HORIZON,M/HORIZON)
    if A==100 and L==200:
        opts=tuning_options(key)
        ans['main/'+TUNED]=m(*opts[lock['two_matched7']])
        ans['main/'+NINE]=m(*opts[lock['two_full9']])
        ans['main/VMAT-Lite']=('VMAT-Lite',)
        for x,y in itertools.product((.25,1.,4.),(.5,1.,2.)):
            ans[f'ab/miss/{x:g}/{y:g}']=m(x*L/HORIZON,y*M/HORIZON)
        for c in (5,8,16):
            ans[f'ab/cap/{c}/two']=m(L/HORIZON,M/HORIZON,c)
            ans[f'ab/cap/{c}/single']=m(gg,gg,c)
    return ans


def args_id(arg):
    return '/'.join(format(v,'.15g') if isinstance(v,float) else str(v) for v in arg)


def other(env,key,seeds,method):
    ds,M,A,L,mode=key;mu=env.mu;T=env.T
    if method=='GLR-klUCB':
        ret=[]
        for h,seed in enumerate(seeds):
            coins=COINS[SEED_INDEX[seed],:T,:A];path=env.states[:,h]
            reward=np.empty((T,A),np.uint8)
            for s in range(0,T,4096):
                sl=slice(s,min(s+4096,T));reward[sl]=coins[sl]<mu[path[sl]]
            perm=np.random.default_rng([seed,391]).permutation(A).astype(np.int32)
            aa=np.empty(T,np.uint8);res=LIB.run_glr(T,A,L,reward.ctypes.data,perm.ctypes.data,aa.ctypes.data)
            env.actions[:,h]=aa;ret.append(dict(global_resets=res))
        env.round=T;return ret
    if method=='SW-UCB':return old.sw(env)
    if method=='MASTER-UCB':return old.master(env)
    if method in ('Known-M-FS','Dedup-opt-FS','All-arm-FS'):
        opt=np.unique(mu.argmax(1)).tolist()
        support=list(range(A)) if method=='All-arm-FS' else opt.copy()
        if method=='Known-M-FS':support.extend([v for v in range(A) if v not in opt][:M-len(opt)])
        return stress.fixedshare(env,support)
    if method=='Known-prototype-mTS':return stress.oracle_mts(env,mu)
    if method!='VMAT-Lite':raise ValueError(method)
    ds=[]
    for h,seed in enumerate(seeds):
        p=t1.parameters(T,A,M,L,True);v=t1.VMAT(p,t1.Coins(p,seed+300));coins=COINS[SEED_INDEX[seed]]
        for t,r in enumerate(env.states[:,h]):
            arm=v.act(t);env.actions[t,h]=arm;v.observe(t,int(coins[t,arm]<mu[r,arm]))
        ds.append(dict(final_S=v.S,updates=v.updates,loose=v.lifetime['loose'],strict=v.lifetime['strict'],
                       admissions=v.events,aborts=v.aborts,fallback=v.fallback))
    env.round=T;return ds


def worker(job):
    phase,key,params=job;start=time.monotonic();cpu=time.process_time();seeds=get_seeds(phase)
    env=Batch(key,seeds)
    if params[0]=='mts':diag=mts(env,*params[1:])
    else:diag=other(env,key,seeds,params[0])
    assert env.round==HORIZON
    vals=[]
    for i,seed in enumerate(seeds):
        z=count_row(env,i);z['seed']=seed
        if phase=='test':
            z['diagnostics']=diag[i]
            if params[0]=='mts':z['recovery']=recovery(env.mu,diag[i])
        vals.append(z)
    return key,args_id(params),dict(parameters=list(params),rows=vals,seconds=time.monotonic()-start,cpu_s=time.process_time()-cpu)


def pool_run(jobs,workers):
    out={};start=time.monotonic()
    with mp.get_context('fork').Pool(workers) as pool:
        for i,(key,tag,z) in enumerate(pool.imap_unordered(worker,jobs,chunksize=1),1):
            out[key,tag]=z
            if i%50==0:print('completed',i,'/',len(jobs),jobs[0][0],'batches in',round(time.monotonic()-start,1),'s',flush=True)
    return out


def stat(values):
    v=np.asarray(values,float);z=v[BOOT].mean(1)
    return dict(mean=float(v.mean()),sample_sd=float(v.std(ddof=1)) if len(v)>1 else None,
                ci95=np.quantile(z,[.025,.975]).tolist())


def summarize(run):
    rows=run['rows'];out={k:stat([r[k] for r in rows]) for k in ('regret','late_regret')}
    for k in ('final_library','promotions','evictions','late_promotions','late_evictions'):
        out[k]=stat([r['diagnostics'][k] for r in rows]) if 'recovery' in rows[0] else None
    out['recovered']=stat([r['recovery']['matched'] for r in rows]) if 'recovery' in rows[0] else None
    return out


def compare(u,v):
    ret={}
    for f in ('regret','late_regret'):
        a=np.array([r[f] for r in u['rows']]);b=np.array([r[f] for r in v['rows']])
        assert [r['seed'] for r in u['rows']]==[r['seed'] for r in v['rows']]
        delta=a-b;ratio=a[BOOT].mean(1)/np.maximum(1e-30,b[BOOT].mean(1))
        ret[f]=dict(**stat(delta),paired_values=delta.tolist(),wins=int((delta<0).sum()),
                    ratio=float(a.mean()/max(b.mean(),1e-30)),ratio_ci95=np.quantile(ratio,[.025,.975]).tolist())
    return ret


def main():
    global SMOKE, HORIZON, SEED_INDEX, COINS, PATHS, MEANS, LIB, BOOT
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=6)
    p.add_argument('--data',type=Path,default=PROJECT/'data')
    a=p.parse_args();SMOKE=a.smoke;HORIZON=2500 if SMOKE else 100000;start=time.monotonic()
    prefix='smoke' if SMOKE else 'results';work=HERE/('.smoke' if SMOKE else '.full');work.mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(work)
    tables={'movielens':movie_table(a.data),'kuairec':kuai_table(a.data)}
    MEANS={(name,int(m)):np.asarray(tab['means']) for name,z in tables.items() for m,tab in z['tables'].items()}
    print('construction',[(k,len(z['user_ids']),[(m,t['diagnostics']['100']['min_cell_count'],t['diagnostics']['100']['distinct_optima']) for m,t in z['tables'].items()]) for k,z in tables.items()],flush=True)
    LIB=t1.build_kernel(work);t1.control_checks(LIB)
    training=get_seeds('val');testing=get_seeds('test')
    seeds=testing+training;SEED_INDEX={s:i for i,s in enumerate(seeds)}
    COINS=np.empty((len(seeds),HORIZON,200),np.float32)
    for s,i in SEED_INDEX.items():np.random.default_rng([s,90013]).random(out=COINS[i],dtype=np.float32)
    cc=cases();PATHS={};streams={}
    for _,M,_,L,mode in cc:
        for seed in seeds:
            sk=(M,L,mode,seed)
            if sk in PATHS:continue
            dur,seq=make_stream(HORIZON,L,M,seed,mode)
            PATHS[sk]=np.repeat(seq,dur).astype(np.uint8)
            streams['/'.join(map(str,sk))]=dict(durations=dur.tolist(),regimes=seq.tolist())
    tasks=[];valkeys={}
    for key in cc:
        options=tuning_options(key);valkeys[key]=options
        for rec,nov in dict.fromkeys(options.values()):tasks.append(('val',key,('mts',rec,nov,max(8,key[1]))))
    # Largest action sets first to limit last-worker tails.
    tasks.sort(key=lambda z:-z[1][2])
    print('validation started',len(tasks),'batches',flush=True)
    validated=pool_run(tasks,a.workers);locks={};grids={}
    for key in cc:
        grid={}
        for label,(r,n) in valkeys[key].items():grid[label]=validated[key,args_id(('mts',r,n,max(8,key[1])))]
        metric=lambda v:st.mean(z['regret'] for z in grid[v]['rows'])
        item=dict(single=min(SINGLE_GRID,key=metric))
        if key[2:4]==(100,200):
            item.update(two_matched7=min([f'{x:g}x/{y:g}x' for x,y in MATCHED],key=metric),
                        two_full9=min([f'{x:g}x/{y:g}x' for x,y in TWO_GRID],key=metric))
        locks[cc[key]]=item;grids[cc[key]]=grid
    lock=dict(utc=time.strftime('%FT%TZ',time.gmtime()),validation_seeds=training,heldout_seeds=testing,choices=locks,
              matched_grid=MATCHED,full_grid=TWO_GRID,single_grid=SINGLE_GRID)
    old.write(work/'validation_lock.json',lock)
    print('validation lock committed',lock['utc'],'elapsed',round(time.monotonic()-start,1),flush=True)
    tasks=[];aliases={}
    for key in cc:
        names=test_options(key,locks[cc[key]]);aliases[key]={k:args_id(v) for k,v in names.items()}
        for arg in dict.fromkeys(names.values()):tasks.append(('test',key,arg))
    tasks.sort(key=lambda z:-z[1][2]);print('test started',len(tasks),'unique batches',flush=True)
    tested=pool_run(tasks,a.workers)
    BOOT=np.random.default_rng(82911).integers(len(testing),size=(10000,len(testing)))
    meta=dict(smoke=SMOKE,horizon=HORIZON,test_seeds=testing,validation_seeds=training,validation_lock_utc=lock['utc'],
        worker_count=a.workers,bootstrap_draws=10000,bootstrap_seed=82911,python=platform.python_version(),
        numpy=np.__version__,pyarrow=pa.__version__,policy='one observed Bernoulli reward for chosen arm per round',
        unique_validation_batches=len(validated),unique_test_batches=len(tested))
    abl={}
    for name,table in tables.items():
        results={}
        for key,tag in cc.items():
            if key[0]!=name:continue
            names={k[5:]:v for k,v in aliases[key].items() if k.startswith('main/')}
            runs={v:tested[key,v] for v in sorted(set(names.values()))}
            z={m:summarize(runs[j]) for m,j in names.items()}
            contrasts={m:compare(runs[names[TWO]],runs[names[m]]) for m in (SINGLE,DEFAULT,'GLR-klUCB','Dedup-opt-FS')}
            if TUNED in names:
                contrasts['tuned7_vs_single']=compare(runs[names[TUNED]],runs[names[SINGLE]])
                contrasts['tuned9_vs_single']=compare(runs[names[NINE]],runs[names[SINGLE]])
            results[tag]=dict(methods=names,runs=runs,summary=z,contrasts=contrasts,choices=locks[tag],validation=grids[tag])
            if key[2:4]==(100,200):
                ab={k[3:]:v for k,v in aliases[key].items() if k.startswith('ab/')}
                ar={v:tested[key,v] for v in sorted(set(ab.values()))}
                abl[tag]=dict(methods=ab,runs=ar,summary={k:summarize(ar[v]) for k,v in ab.items()},
                              vs_default_two={k:compare(ar[v],runs[names[TWO]]) for k,v in ab.items()})
        old.write(HERE/f'{prefix}_t2_{name}.json',dict(**meta,table=table,cases=results,streams=streams,
                  elapsed_s_at_write=time.monotonic()-start))
    old.write(HERE/f'{prefix}_t2_ablations.json',dict(**meta,cases=abl,elapsed_s_at_write=time.monotonic()-start))
    print('complete',len(cc),'main cells',len(abl),'ablation cells',round(time.monotonic()-start,2),'seconds',flush=True)


if __name__=='__main__':main()

