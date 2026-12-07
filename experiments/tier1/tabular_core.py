"""MovieLens recurring Bernoulli bandit screen: vectorized CPU policies and paired evaluation."""
import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import signal
import statistics
import time
from array import array
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy

ACTIONS=(10,25,50,100)
LS=(50,200)
SEEDS=(11,22,33,44,55)
M=5
METHODS=('GLR-UCB','SW-UCB','MASTER-UCB','Online-mTS','MemMon-UCB')
MEMORYLESS=METHODS[:3]


def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':')));tmp.replace(path)


def lloyd(x,seed):
    rng=np.random.default_rng(seed);squared=(x*x).sum(1);best=None
    for _ in range(5):
        centers=[x[rng.integers(len(x))].copy()]
        nearest=((x-centers[0])**2).sum(1)
        for __ in range(1,M):
            centers.append(x[rng.choice(len(x),p=nearest/nearest.sum())].copy())
            nearest=np.minimum(nearest,((x-centers[-1])**2).sum(1))
        c=np.stack(centers);previous=None
        for it in range(100):
            distances=squared[:,None]+(c*c).sum(1)-2*x@c.T
            labels=distances.argmin(1)
            if previous is not None and np.array_equal(labels,previous):break
            previous=labels;c=np.stack([x[labels==j].mean(0) for j in range(M)])
        inertia=float(((x-c[labels])**2).sum())
        if best is None or inertia<best[0]:best=(inertia,labels.copy(),it+1)
    return best


def cover(mask):
    """Exact minimum-cardinality cover by DP over competitor masks."""
    n,k=mask.shape;full=(1<<k)-1;solutions={0:()}
    for a,row in enumerate(mask):
        bits=sum(1<<j for j in np.flatnonzero(row))
        for v,path in list(solutions.items()):
            dest=v|bits
            if dest not in solutions or len(path)+1<len(solutions[dest]):solutions[dest]=path+(a,)
    return list(solutions[full]) if full in solutions else None


def diagnostics(hit,obs):
    p=hit/obs;opt=p.argmax(1);u=np.sort(p,axis=1);gaps=u[:,-1]-u[:,-2]
    pairs=[[i,j] for i in range(M) for j in range(i+1,M) if opt[i]==opt[j]]
    covers={}
    for threshold in (0.,.05,.10,.20):
        sets=[]
        for i in range(M):
            js=[j for j in range(M) if j!=i]
            if threshold==0:mask=(hit[i]*obs[js]!=hit[js]*obs[i]).T
            else:mask=(np.abs(p[i]-p[js])>=threshold).T
            sets.append(cover(mask))
        covers[str(threshold)]=dict(sets=sets,m_i=[len(z) if z is not None else None for z in sets],
                    m=max(map(len,sets)) if all(z is not None for z in sets) else None)
    return dict(optimal_arms=opt.tolist(),optimal_sets=[np.flatnonzero(hit[i]*obs[i,opt[i]]==hit[i,opt[i]]*obs[i]).tolist() for i in range(M)],
                gaps=gaps.tolist(),gap_min_median_max=[float(gaps.min()),float(np.median(gaps)),float(gaps.max())],
                hidden_pairs=pairs,pairs_total=10,hidden_rate=len(pairs)/10,monitoring=covers)


def real_table(root):
    ratings=pd.read_csv(root/'ratings.csv',usecols=['userId','movieId','rating'],dtype={'userId':'int32','movieId':'int32','rating':'float32'})
    counts=ratings.groupby('movieId').size().rename('n').reset_index().sort_values(['n','movieId'],ascending=[False,True])
    top=counts.iloc[:100];ids=top.movieId.to_numpy();lookup=np.full(int(ratings.movieId.max())+1,-1,np.int32);lookup[ids]=np.arange(100)
    rank=lookup[ratings.movieId.to_numpy()];keep=rank>=0;u=ratings.userId.to_numpy()[keep];a=rank[keep];y=ratings.rating.to_numpy()[keep]
    full_n=len(ratings);del ratings,rank,keep
    users=np.flatnonzero(np.bincount(u)>=60);sel=np.isin(u,users)
    u,a,y=np.searchsorted(users,u[sel]),a[sel],y[sel]
    x=np.full((len(users),100),np.nan);x[u,a]=y
    assert np.isfinite(x).sum()==len(y) and np.all(np.isfinite(x).sum(1)>=60)
    mu=np.nanmean(x,axis=0);x=np.where(np.isnan(x),mu,x)
    inertia,labels,iterations=lloyd(x,1729)
    order=np.argsort([x[labels==i].mean() for i in range(M)])
    labels=np.argsort(order)[labels];flat=100*labels[u]+a
    obs=np.bincount(flat,minlength=500).reshape(M,100)
    hit=np.bincount(flat,weights=(y>=4),minlength=500).astype('int64').reshape(M,100)
    assert np.all(obs>0) and obs.sum()==len(y) and hit.sum()==(y>=4).sum()
    titles=pd.read_csv(root/'movies.csv').set_index('movieId').title
    return dict(raw_ratings=full_n,eligible_users=len(users),eligible_observations=len(y),cluster_sizes=np.bincount(labels).tolist(),
                eligible_user_ids=users.tolist(),cluster_by_user=labels.tolist(),cluster_rating_centers=[x[labels==i].mean(0).tolist() for i in range(M)],
                top_movie_ids=ids.tolist(),titles=titles.loc[ids].tolist(),global_popularity=top.n.tolist(),
                kmeans_seed=1729,inertia=inertia,lloyd_iterations=iterations,imputation_means=mu.tolist(),
                successes=hit.tolist(),observations=obs.tolist(),means=(hit/obs).tolist(),
                diagnostic={str(k):diagnostics(hit[:,:k],obs[:,:k]) for k in ACTIONS})


def lengths(total,n,rng):
    w=rng.gamma(shape=3.,scale=1.,size=n);rem=total-n
    z=rem*(.3/n+.7*w/w.sum());ans=np.floor(z).astype(int)+1
    ans[np.argsort(-(z-np.floor(z)))[:total-ans.sum()]]+=1
    assert min(ans)>=1 and ans.sum()==total
    return ans


def make_stream(T,L,seed,scenario):
    rng=np.random.default_rng(np.random.SeedSequence([seed,L,173]))
    n=L//2;dur=np.r_[lengths(T//2,n,rng),lengths(T-T//2,L+1-n,rng)]
    perm=rng.permutation(M);rng=np.random.default_rng([seed,L,408,int(scenario=='open')])
    if scenario=="open" and (n<6 or L+1-n<10):raise ValueError("insufficient segments for repeated open-world coverage")
    while True:
        seq=[]
        for j in range(L+1):
            pool=perm if scenario=='closed' or j>=n else perm[:3]
            if scenario=='open' and j==n:pool=perm[3:]
            if j:pool=pool[pool!=seq[-1]]
            seq.append(int(rng.choice(pool)))
        if scenario=='closed' and min(np.bincount(seq,minlength=M))>=2:break
        if scenario=='open' and min(np.bincount(seq[:n],minlength=M)[perm[:3]])>=2 and min(np.bincount(seq[n:],minlength=M))>=2:break
    assert np.all(np.diff(seq)!=0)
    return dur,np.asarray(seq)


def prepare_world(table,T,smoke):
    global WORLD
    mu=np.asarray(table['means']);world=[]
    for seed in ((11,) if smoke else SEEDS):
        # A common potential-outcome uniform for each (seed, round, original arm).
        coins=np.random.default_rng([seed,8317]).random((T,100),dtype=np.float32)
        for L in ((20,30) if smoke else LS):
            for scen in ('closed','open'):
                dur,seq=make_stream(T,L,seed,scen);r=np.repeat(seq,dur)
                rewards=np.empty((T,100),np.uint8)
                for offset in range(0,T,4096):
                    sl=slice(offset,offset+4096);rewards[sl]=coins[sl]<mu[r[sl]]
                world.append(dict(seed=seed,L=L,scenario=scen,durations=dur,regimes=seq,path=r,rewards=rewards))
    WORLD=world


class Bandit:
    """Policy-facing one-pull interface. The simulator alone holds the latent schedule."""
    def __init__(self,A,T,world):
        self.A=A;self.T=T;self.n=len(world);self.L=np.array([w['L'] for w in world])
        self.row=np.arange(self.n);self.actions=np.empty((T,self.n),np.uint8);self.round=0
        self._outcomes=np.stack([w['rewards'][:,:A] for w in world],axis=1)
    def pull(self,t,a):
        assert t==self.round and a.shape==(self.n,) and np.all((a>=0)&(a<self.A))
        self.actions[t]=a;self.round+=1
        return self._outcomes[t,self.row,a].astype(np.int32)


def ucb(n,s,bonus):
    # Wide indices preserve ordering above one; unseen arms get first pulls.
    return np.where(n>0,s/np.maximum(n,1)+bonus/np.sqrt(np.maximum(n,1)),1e3)


def rng_for(A,method):
    return np.random.default_rng([34211,A,METHODS.index(method)])


def sw(env):
    rng=rng_for(env.A,'SW-UCB');N,A,T=env.n,env.A,env.T;i=env.row
    window=np.ceil(np.sqrt(A*T*np.log(T/env.L+1)/env.L)).astype(int).clip(A+1,T)
    ring=int(window.max());acts=np.zeros((ring,N),np.int32);wins=np.zeros_like(acts)
    n=np.zeros((N,A),np.int32);s=np.zeros_like(n)
    bonus=np.sqrt(.5*np.log(window))[:,None];ties=rng.random((N,A))*1e-10
    for t in range(T):
        drop=t>=window;old=(t-window)%ring
        n[i,acts[old,i]]-=drop;s[i,acts[old,i]]-=wins[old,i]*drop
        a=(ucb(n,s,bonus)+ties).argmax(1);y=env.pull(t,a)
        n[i,a]+=1;s[i,a]+=y;acts[t%ring]=a;wins[t%ring]=y
    return [dict(window=int(w)) for w in window]


def glr(env):
    rng=rng_for(env.A,'GLR-UCB');N,A,T=env.n,env.A,env.T;i=env.row
    n=np.zeros((N,A),np.int32);s=np.zeros_like(n);age=np.zeros(N,np.int32)
    # No measurements before a reset are reachable from these arm prefixes.
    hist=[[array('i',[0]) for _ in range(A)] for _ in i]
    grid=np.arange(T+1,dtype=np.float64);ent=xlogy(grid,grid)
    freq=np.minimum(.5,np.sqrt(A*env.L/T));period=np.maximum(A,np.ceil(A/freq)).astype(int)
    resets=np.zeros(N,int);checks=np.zeros(N,int);ties=rng.random((N,A))*1e-10
    for t in range(T):
        rotation=age%period;force=rotation<A
        base=(ucb(n,s,np.sqrt(.5*np.log(age+2))[:,None])+ties).argmax(1)
        a=np.where(force,rotation,base);y=env.pull(t,a);n[i,a]+=1;s[i,a]+=y;age+=1
        nn=n[i,a];ss=s[i,a]
        for h,arm,val in zip(i,a,ss):hist[h][arm].append(val)
        for h in np.flatnonzero((nn>=16)&(nn%16==0)):
            arm=a[h];total=nn[h];su=ss[h];checks[h]+=1
            pref=np.frombuffer(hist[h][arm],np.int32)[1:-1];j=grid[1:total].astype(np.int32)
            v=ent[pref]+ent[j-pref]-ent[j]+ent[su-pref]+ent[total-j-su+pref]-ent[total-j]
            z=float(v.max()-ent[su]-ent[total-su]+ent[total]);del pref
            if z>math.log(1+total**1.5/.05):
                hist[h]=[array('i',[0]) for _ in range(A)];n[h]=0;s[h]=0;age[h]=0;resets[h]+=1
    return [dict(global_resets=int(resets[h]),glr_checks=int(checks[h]),forced_fraction=float(freq[h])) for h in i]


def master(env):
    A,N,T=env.A,env.n,env.T;i=env.row;rng=rng_for(A,'MASTER-UCB')
    K=T.bit_length()+1;scale=(2**np.arange(K))
    counts=np.zeros((N,K,A),np.int32);wins=np.zeros_like(counts);ends=np.full((N,K),-1,int)
    start_reward=np.zeros_like(ends)
    block=np.zeros(N,int);order=np.zeros(N,int);cum=np.zeros(N,int)
    delta=np.zeros(N);minopt=np.ones(N);resets=np.zeros(N,int);jobs=np.zeros(N,int)
    tie=rng.random((N,A))*1e-10
    def radius(z):return np.sqrt(A/np.maximum(z,1))
    for t in range(T):
        off=t-block
        starts=(off[:,None]%scale==0)&(scale<=2**order[:,None])
        h,k=np.where(starts)
        if len(h):
            prob=np.sqrt(scale[k]/(2.**order[h]));accepted=rng.random(len(h))<prob
            h,k=h[accepted],k[accepted]
            counts[h,k]=0;wins[h,k]=0;ends[h,k]=t+scale[k]-1;start_reward[h,k]=cum[h];jobs+=np.bincount(h,minlength=N)
        active=(ends>=t).argmax(1);n=counts[i,active];s=wins[i,active]
        optimism=ucb(n,s,np.sqrt(.5*np.log(n.sum(1)+2))[:,None]);a=(optimism+tie).argmax(1)
        opt=np.minimum(1,optimism[i,a]);y=env.pull(t,a);counts[i,active,a]+=1;wins[i,active,a]+=y
        cum+=y;delta+=opt-y;minopt=np.minimum(minopt,opt)
        # Shortest active instance handles the only feedback; use interval-wide
        # rewards for Test 1 and cumulative optimism shortfall for Test 2.
        h,k=np.where(ends==t);fail=delta/(off+1)>3*radius(off+1)
        if len(h):
            bad=(cum[h]-start_reward[h,k])/scale[k]>=minopt[h]+9*radius(scale[k])
            fail[h[bad]]=True
        done=(off+1)==2**order;reset=done|fail;resets+=fail
        order=np.where(fail,0,np.where(done,order+1,order))
        if np.any(reset):
            block[reset]=t+1;ends[reset]=-1;cum[reset]=0;delta[reset]=0;minopt[reset]=1
    return [dict(stationarity_restarts=int(resets[h]),scheduled_instances=int(jobs[h])) for h in i]


CAPACITY=8
def online_mts(env):
    A,N,T=env.A,env.n,env.T;i=env.row;rng=rng_for(A,'Online-mTS')
    n=np.zeros((N,CAPACITY,A));s=np.zeros_like(n);K=np.ones(N,int)
    p=np.zeros((N,CAPACITY));p[:,0]=1.;pn=np.zeros(N)
    cn=np.zeros((N,A));cs=np.zeros_like(cn)
    hazard=env.L/T;levels=np.arange(CAPACITY);born=np.zeros(N,int);replaced=np.zeros(N,int)
    for t in range(T):
        live=levels<K[:,None]
        birth=hazard/(K+1);prior=(1-hazard[:,None])*p+birth[:,None]*live
        newprior=(1-hazard)*pn+birth
        # Moment-match the mixture of a surviving novel-state hypothesis and
        # a newly born Beta(1,1) hypothesis before observing this round.
        carry=(1-hazard)*pn/newprior
        cn*=carry[:,None];cs*=carry[:,None]
        choose=(rng.random(N)[:,None]>np.cumsum(prior,axis=1)).sum(1);novel=choose>=K
        slot=np.minimum(choose,K-1)
        nn=np.where(novel[:,None],cn,n[i,slot]);ss=np.where(novel[:,None],cs,s[i,slot])
        a=rng.beta(1+ss,1+np.maximum(0,nn-ss)).argmax(1)
        y=env.pull(t,a);mu=(1+s[i,:,a])/(2+n[i,:,a]);nm=(1+cs[i,a])/(2+cn[i,a])
        p=prior*np.where(y[:,None],mu,1-mu);pn=newprior*np.where(y,nm,1-nm)
        den=p.sum(1)+pn;p/=den[:,None];pn/=den
        n[i,:,a]+=p;s[i,:,a]+=p*y[:,None];cn[i,a]+=1;cs[i,a]+=y
        for h in np.flatnonzero((pn>=.60)&(cn.sum(1)>=8)):
            dest=K[h]
            if dest==CAPACITY:
                dest=int(p[h].argmin());pn[h]+=p[h,dest];replaced[h]+=1
            else:K[h]+=1
            n[h,dest]=cn[h];s[h,dest]=cs[h];p[h,dest]=pn[h]
            pn[h]=0.;cn[h]=0.;cs[h]=0.;born[h]+=1
    return [dict(final_library=int(K[h]),novel_promotions=int(born[h]),replacements=int(replaced[h]),
                 novelty_posterior=float(pn[h])) for h in i]


def monitor_arms(s,n,active):
    K,A=n.shape
    mu=(s+1)/(n+2);var=mu*(1-mu)/(n+3)
    if K==1:return [int(mu[active].argmax())]
    other=[j for j in range(K) if j!=active]
    sep=np.abs(mu[active]-mu[other])/np.sqrt(var[active]+var[other])
    eligible=(n[active]>=3)&(n[other]>=3)&(sep>=1.)
    remaining=np.ones(len(other),bool);result=[]
    while remaining.any():
        weights=eligible[remaining].sum(0)
        if weights.max()==0:
            # Unresolved pairs use their most promising exploratory contrast.
            result.append(int(np.argmax(np.max(sep[remaining],axis=0))));break
        strength=np.minimum(sep[remaining],10.).sum(0)
        a=int(np.argmax(weights+1e-6*strength));result.append(a)
        remaining&=~eligible[:,a]
    return sorted(set(result))


def memmon(env):
    A,N,T=env.A,env.n,env.T;i=env.row;rng=rng_for(A,'MemMon-UCB')
    n=np.zeros((N,CAPACITY,A),np.int32);s=np.zeros_like(n)
    K=np.ones(N,int);active=np.zeros(N,int);levels=np.arange(CAPACITY)
    W=np.clip(T//(4*(env.L+1)),32,128);localn=np.zeros((N,A),np.int32);locals_=np.zeros_like(localn)
    ra=np.zeros((int(W.max()),N),np.int32);ry=ra.copy();pos=np.zeros(N,int);size=np.zeros(N,int)
    finish=np.full(N,-1,int);idarm=np.zeros(N,int)
    mon=np.zeros((N,CAPACITY),int);m=np.ones(N,int)
    tie=rng.random((N,A))*1e-10
    lf=np.r_[0.,np.cumsum(np.log(np.arange(1,T+4,dtype=np.float64)))]
    births=np.zeros(N,int);changes=births.copy();replaced=births.copy()
    probes=births.copy();sentinels=births.copy();identsteps=births.copy();sum_m=births.copy();alarms=births.copy()
    for t in range(T):
        if t%8==0 and t:
            kk=int(K.max());bn=n[:,:kk];bs=s[:,:kk];bf=bn-bs
            succ=locals_[:,None,:];failure=(localn-locals_)[:,None,:]
            # Beta-binomial integrated sequence evidence, against committed
            # (pre-window) prototypes. Each candidate receives the same recent window.
            ll=(lf[bs+succ]-lf[bs]+lf[bf+failure]-lf[bf]-lf[bn+localn[:,None,:]+1]+lf[bn+1]).sum(2)
            ll=np.where(levels[:kk]<K[:,None],ll,-np.inf)
            fresh=(lf[locals_]+lf[localn-locals_]-lf[localn+1]).sum(1)-math.log(2)
            score=np.column_stack((ll,fresh));win=score.argmax(1)
            advantage=score[i,win]-ll[i,active];done=(finish>=0)&(t>=finish)
            for h in np.flatnonzero(done):
                dest=int(win[h])
                if dest!=active[h] and advantage[h]>0:
                    if dest==kk:
                        dest=int(K[h])
                        if dest==CAPACITY:
                            strength=n[h].sum(1).astype(float);strength[active[h]]=np.inf
                            dest=int(strength.argmin());replaced[h]+=1
                        else:K[h]+=1
                        n[h,dest]=0;s[h,dest]=0;births[h]+=1
                    active[h]=dest;changes[h]+=1
                    n[h,dest]+=localn[h];s[h,dest]+=locals_[h]
                    localn[h]=0;locals_[h]=0;size[h]=0;pos[h]=0
                finish[h]=-1
            threshold=np.maximum(2.,np.log((T/(env.L*W)).clip(1,None))+np.log(K+1))
            begin=(~done)&(finish<0)&(size>=24)&(win!=active)&(advantage>=threshold)
            finish[begin]=t+24;alarms+=begin
            for h in np.flatnonzero(finish>=0):
                # Expected information gain of an arm for plausible known
                # regimes plus a fresh prior, downweighted by recent exposure.
                pr=np.exp(score[h]-score[h].max());pr/=pr.sum()
                mu=np.vstack(((s[h,:kk]+1)/(n[h,:kk]+2),np.full((1,A),.5)))
                entropy=lambda x:-x*np.log(x)-(1-x)*np.log1p(-x)
                gain=entropy(pr@mu)-pr@entropy(mu)
                idarm[h]=np.argmax(gain/np.sqrt(1+localn[h])+tie[h])
        if t%32==0:
            for h in i:
                arms=monitor_arms(s[h,:K[h]],n[h,:K[h]],active[h])
                m[h]=len(arms);mon[h,:len(arms)]=arms
        nn=n[i,active]+localn;ss=s[i,active]+locals_
        a=(ucb(nn,ss,math.sqrt(.5*math.log(t+2)))+tie).argmax(1)
        monitor=rng.random(N)<np.minimum(1.,np.sqrt(env.L*m/T))
        sentinel=rng.random(N)<min(1.,math.sqrt(M*A/T))
        identified=finish>=0
        pick=(rng.random(N)*m).astype(int)
        a=np.where(monitor,mon[i,pick],a);a=np.where(identified,idarm,a)
        a=np.where(sentinel,rng.integers(A,size=N),a)
        probes+=monitor&~identified&~sentinel;sentinels+=sentinel;identsteps+=identified&~sentinel;sum_m+=m
        y=env.pull(t,a)
        full=size==W;h=i[full];arm=ra[pos[h],h];val=ry[pos[h],h]
        localn[h,arm]-=1;locals_[h,arm]-=val;n[h,active[h],arm]+=1;s[h,active[h],arm]+=val
        ra[pos,i]=a;ry[pos,i]=y;pos=(pos+1)%W;size=np.minimum(W,size+1)
        localn[i,a]+=1;locals_[i,a]+=y
    return [dict(final_library=int(K[h]),novel_promotions=int(births[h]),replacements=int(replaced[h]),
                 identified_switches=int(changes[h]),alarms=int(alarms[h]),monitor_pulls=int(probes[h]),
                 sentinel_pulls=int(sentinels[h]),identification_pulls=int(identsteps[h]),
                 mean_monitor_set=float(sum_m[h]/T),evidence_window=int(W[h])) for h in i]


CALLS=dict(zip(METHODS,(glr,sw,master,online_mts,memmon)))


def worker(job):
    A,method=job;T=len(WORLD[0]['path']);start=time.monotonic()
    env=Bandit(A,T,WORLD)
    cpu=time.process_time()
    def over_budget(signum,frame):raise TimeoutError('common policy CPU allowance exceeded')
    signal.signal(signal.SIGPROF,over_budget);signal.setitimer(signal.ITIMER_PROF,180.)
    try:details=CALLS[method](env)
    finally:signal.setitimer(signal.ITIMER_PROF,0.)
    cpu=time.process_time()-cpu
    assert env.round==T
    rows=[]
    for h,w in enumerate(WORLD):
        means=MU[:,:A];best=means.argmax(1);r=w['path'];a=env.actions[:,h]
        loss=means[r,best[r]]-means[r,a];starts=np.r_[0,np.cumsum(w['durations'])[:-1]]
        regret=np.add.reduceat(loss,starts);assert np.all(regret>=-1e-10)
        hidden=np.r_[False,best[w['regimes'][1:]]==best[w['regimes'][:-1]]]
        seg=np.repeat(np.arange(len(starts)),w['durations'])
        pulls=np.bincount(seg*A+a,minlength=len(starts)*A).reshape(-1,A)
        check=(pulls*(means.max(1)[w['regimes'],None]-means[w['regimes']])).sum(1)
        assert np.allclose(regret,check) and np.array_equal(pulls.sum(1),w['durations'])
        rows.append(dict(segment_arm_pulls=pulls.tolist(),A=A,policy=method,seed=w['seed'],L=w['L'],scenario=w['scenario'],
            regret=float(regret.sum()),segment_regret=regret.tolist(),hidden_regret=float(regret[hidden].sum()),
            hidden_rounds=int(w['durations'][hidden].sum()),hidden_switches=int(hidden.sum()),
            rewards=int(w['rewards'][np.arange(T),a].sum()),pull_counts=np.bincount(a,minlength=A).tolist(),
            diagnostics=details[h]))
    return rows,dict(A=A,policy=method,seconds=time.monotonic()-start,process_cpu_s=cpu,cpu_allowance_s=180,trajectories=len(WORLD))


def summarize(rows):
    groups={}
    for scenario in ('closed','open'):
        for L in sorted({r['L'] for r in rows}):
            panel={};seeds=sorted({r['seed'] for r in rows})
            for A in ACTIONS:
                by={p:{v['seed']:v for v in rows if v['policy']==p and v['L']==L and v['scenario']==scenario and v['A']==A} for p in METHODS}
                avg={p:statistics.mean(x['regret'] for x in vs.values()) for p,vs in by.items()}
                best=min(MEMORYLESS,key=avg.get)
                panel[str(A)]=dict(means=avg,best_memoryless=best,paired_memmon_over_best=[
                    by['MemMon-UCB'][s]['regret']/min(by[p][s]['regret'] for p in MEMORYLESS) for s in seeds],
                    paired_best_names=[min(MEMORYLESS,key=lambda p:by[p][s]['regret']) for s in seeds])
            slope=lambda vals:float(np.polyfit(np.log(ACTIONS),np.log(vals),1)[0])
            bas=slope([min(panel[str(a)]['means'][p] for p in MEMORYLESS) for a in ACTIONS])
            mem=slope([panel[str(a)]['means']['MemMon-UCB'] for a in ACTIONS])
            at=[r for r in rows if r['scenario']==scenario and r['L']==L and r['A']==100]
            def ratio(field):
                num=sum(r[field] for r in at if r['policy']=='MemMon-UCB')
                den=sum(r[field] for r in at if r['policy']=='Online-mTS')
                return num/den if den>0 else None
            groups[f'{scenario}/{L}']=dict(action_grid=panel,slope_memoryless=bas,slope_memmon=mem,
                g1_seed_wins=sum(x<=.5 for x in panel['100']['paired_memmon_over_best']),
                g2=bas>=.35 and mem<=.2,mts_ratio=ratio('regret'),hidden_mts_ratio=ratio('hidden_regret'),
                hidden_segments=sum(r['hidden_switches'] for r in at if r['policy']=='Online-mTS'),
                hidden_rounds=sum(r['hidden_rounds'] for r in at if r['policy']=='Online-mTS'))
    primary=max(r['L'] for r in rows);g=[groups[f'{sc}/{primary}'] for sc in ('closed','open')]
    ns=len(seeds);o=g[1]
    flags=[all(c['g1_seed_wins']==ns for c in g),all(c['g2'] for c in g),
           o['mts_ratio']<=.85 or (o['hidden_mts_ratio'] is not None and o['hidden_mts_ratio']<=.50)]
    return dict(groups=groups,primary_L=primary,flags=flags,passed=all(flags))


def main():
    global WORLD,MU
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true')
    p.add_argument('--data',type=Path,default=Path('data/ml-20m/ml-20m'))
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--workdir',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args();start=time.monotonic()
    table=real_table(a.data);MU=np.asarray(table['means'])
    assert table['raw_ratings']==20000263 and MU.shape==(5,100)
    print(json.dumps(dict(eligible=table['eligible_users'],clusters=table['cluster_sizes'],
         diagnostics={k:{f:v[f] for f in ['gap_min_median_max','hidden_rate']}|
             {'m':v['monitoring']['0.0']['m']} for k,v in table['diagnostic'].items()})),flush=True)
    T=2500 if a.smoke else 100000;prepare_world(table,T,a.smoke)
    jobs=[(A,method) for A in reversed(ACTIONS) for method in reversed(METHODS)];rows=[];timing=[]
    pool=mp.get_context('fork').Pool(a.workers)
    try:
        it=pool.imap_unordered(worker,jobs)
        for _ in jobs:
            batch,stats=it.next(timeout=max(1,475-(time.monotonic()-start)))
            rows.extend(batch);timing.append(stats)
            print(stats['policy'],stats['A'],round(stats['seconds'],2),'seconds',flush=True)
        pool.close();pool.join()
    except BaseException:
        pool.terminate();pool.join();raise
    s=summarize(rows)
    streams=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in w.items()
              if k in ('seed','L','scenario','durations','regimes')} for w in WORLD]
    result=dict(smoke=a.smoke,T=T,table=table,streams=streams,rows=rows,summary=s,job_timing=timing,
          python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,elapsed_s=time.monotonic()-start)
    write(a.workdir/('smoke_wa1_bandits.json' if a.smoke else 'results_wa1_bandits.json'),result)
    print('gate flags',s['flags'],'elapsed',round(result['elapsed_s'],2),flush=True)


if __name__=='__main__':main()

