"""WA1 CPU stress suite. The archived WA1 pilot supplies GLR-UCB and SW-UCB."""
import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import statistics as st
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import xlogy
import tabular_core as prior

SEEDS=(11,22,33,44,55)
SINGLE='mTS-single-off'
DOUBLE='mTS-two-off'
GATED='mTS-single-on'
CONS='mTS-two-on'
ALL='All-FS-EXP3'
ORACLE='Optimal-set-FS-EXP3'
ESMS='ESMS-FS'
PROTO='Oracle-mTS'
LATE='late'
INT=2**31-1


def apportion(total,weights):
    w=np.asarray(weights,dtype=float);assert total>=len(w)
    share=(total-len(w))*w/w.sum()
    n=1+np.floor(share).astype(int)
    n[np.argsort(-(share-np.floor(share)),kind='stable')[:total-n.sum()]]+=1
    assert n.sum()==total and n.min()>0
    return n


def synth_stream(exp,A,seed,mode,smoke):
    rng=np.random.default_rng([157,exp,seed])
    if exp==1:
        epochs,h=(33,20) if smoke else (129,500)
        dur=np.full(epochs,h);seq=list(range(A))
        while len(seq)<epochs:
            v=rng.integers(A-1);seq.append(int(v+(v>=seq[-1])))
        mu=.5+(np.arange(A)[:,None]+1)*1e-4+.25*np.eye(A)
    else:
        T,L=(3000,20) if smoke else (100000,100)
        if mode=='balanced':dur=apportion(T,np.ones(L+1))
        elif mode=='dyadic':
            # Short excursions and long residences, with no positive dwell floor beyond one.
            w=np.exp2(rng.permutation(np.arange(L+1)%14))
            dur=apportion(T,w)
        else:
            dur=np.r_[int(.70*T),int(.10*T),apportion(T-int(.70*T)-int(.10*T),np.ones(L-1))]
        seq=np.arange(L+1)%2;mu=np.full((2,A),.45);mu[:,0]=.60;mu[1,1]=.80
    return np.asarray(dur,int),np.asarray(seq,int),mu


def setup(smoke,path):
    saved=json.loads(path.read_text());table=np.array(saved['table']['means']);world={};means={}
    seeds=SEEDS[:1] if smoke else SEEDS
    for exp,As,modes in [(1,(4,8,16),('equal',)),(2,(8,32,128),('balanced','dyadic',LATE)),(3,(100,),('closed','open'))]:
        for A in As:
            rows=[]
            for seed in seeds:
                for mode in modes:
                    if exp==3:
                        w=next(w for w in saved['streams'] if w['L']==200 and w['scenario']==mode and w['seed']==seed)
                        dur=np.array(w['durations']);seq=np.array(w['regimes']);mu=table
                        if smoke:dur=apportion(3000,dur)
                    else:dur,seq,mu=synth_stream(exp,A,seed,mode,smoke)
                    T=int(dur.sum());states=np.repeat(seq,dur)
                    rseed=[seed,8317] if exp==3 else [seed,exp,8147]
                    # Nested synthetic action sets share each round's common uniforms.
                    maxA={1:16,2:128,3:100}[exp]
                    rng=np.random.default_rng(rseed);y=np.empty((T,A),np.uint8)
                    for start in range(0,T,2048):
                        end=min(start+2048,T)
                        coins=rng.random((end-start,maxA),dtype=np.float32)[:,:A]
                        y[start:end]=coins<mu[states[start:end]]
                    rows.append(dict(seed=seed,mode=mode,L=len(seq)-1,dur=dur,seq=seq,rewards=y))
            world[exp,A]=rows;means[exp,A]=mu
    return world,means


def sampling(p,u):
    return np.minimum((np.cumsum(p,axis=1)<u[:,None]).sum(1),p.shape[1]-1)


def fs_rates(K,L,T):
    # Switching-path negative log prior: a uniform initial arm and L transitions.
    K=np.asarray(K);share=L/(T-1)
    entropy=-share*np.log(share)-(1-share)*np.log1p(-share)
    cost=np.log(K)+(T-1)*entropy+L*np.log(np.maximum(K-1,1))
    return share,np.sqrt(2*cost/(K*T))


def fs_update(p,chosen,y,allowed,share,eta,which):
    idx=np.flatnonzero(which)
    if not len(idx):return
    a=chosen[idx];v=p[idx,a];K=allowed[idx].sum(1)
    new=v*np.exp(-eta[idx]*(1-y[idx])/np.maximum(v,1e-30))
    sub=p[idx].copy();sub[np.arange(len(idx)),a]=new
    sub/=np.maximum(sub.sum(1,keepdims=True),1e-30)
    switch=share[idx]/np.maximum(K-1,1)
    nxt=(1-share[idx,None]-switch[:,None])*sub+switch[:,None]*allowed[idx]
    p[idx]=np.where((K==1)[:,None],allowed[idx],nxt)


def fixedshare(env,subset):
    i=env.row;rng=np.random.default_rng([3901,env.A])
    allowed=np.zeros((env.n,env.A),bool);allowed[:,subset]=True
    p=allowed/len(subset);share,eta=fs_rates(allowed.sum(1),env.L,env.T)
    for t in range(env.T):
        a=sampling(p,rng.random(env.n));y=env.pull(t,a)
        fs_update(p,a,y,allowed,share,eta,np.ones(env.n,bool))
    return [dict(known_actions=list(map(int,subset)),promotions=None,evictions=None) for _ in i]


def oracle_mts(env,mu):
    M=len(mu);rng=np.random.default_rng([3801,env.A])
    p=np.full((env.n,M),1/M);h=env.L/env.T;best=mu.argmax(1)
    for t in range(env.T):
        if t:p=(1-h[:,None])*p+h[:,None]*(1-p)/(M-1)
        a=best[sampling(p,rng.random(env.n))];y=env.pull(t,a)
        prob=mu[:,a].T;p*=np.where(y[:,None],prob,1-prob);p/=p.sum(1,keepdims=True)
    return [dict(known_prototypes=M)]*env.n


def mts(env,M,two,gate):
    """Same approximate Bayesian filter in every factorial cell."""
    N,A,T=env.n,env.A,env.T;i=env.row;capacity=max(8,M)
    rng=np.random.default_rng([34211,A,3]);K=np.ones(N,int);idx=np.arange(capacity)
    n=np.zeros((N,capacity,A));s=np.zeros_like(n);cn=np.zeros((N,A));cs=np.zeros_like(cn)
    p=np.zeros((N,capacity));p[:,0]=1;pn=np.zeros(N)
    rec=env.L/T;nov=np.full(N,M/T) if two else rec.copy();stay=1-rec-nov
    assert np.all(stay>0)
    births=[[] for _ in i];evictions=[[] for _ in i]
    # Prequential log evidence. Compare novelty with EACH existing prototype
    # over the SAME trailing window; scores are accumulated before fitting y.
    widths=(16,32,64,128,256);length=max(widths)
    prefix=np.zeros((length+1,N,capacity));acc=np.zeros((N,capacity));age=np.zeros(N,int)
    qualified=np.zeros(N,int);gated_updates=np.zeros(N,int)
    for t in range(T):
        live=idx<K[:,None]
        known=stay[:,None]*p+(rec/K)[:,None]*live
        new=stay*pn+nov
        carry=stay*pn/new;cn*=carry[:,None];cs*=carry[:,None]
        pick=(rng.random(N)[:,None]>np.cumsum(known,1)).sum(1);unknown=pick>=K
        slot=np.minimum(pick,K-1)
        nn=np.where(unknown[:,None],cn,n[i,slot]);ss=np.where(unknown[:,None],cs,s[i,slot])
        a=rng.beta(1+ss,1+np.maximum(nn-ss,0)).argmax(1);y=env.pull(t,a)
        mu=(1+s[i,:,a])/(2+n[i,:,a]);candidate=(1+cs[i,a])/(2+cn[i,a])
        like=np.where(y[:,None],mu,1-mu);clike=np.where(y,candidate,1-candidate)
        p=known*like;pn=new*clike;den=p.sum(1)+pn;p/=den[:,None];pn/=den
        if gate:
            acc+=np.log(clike)[:,None]-np.log(like)
            prefix[(t+1)%(length+1)]=acc;age+=1
            confident=p.max(1)>=.80;gated_updates+=confident
            credit=p*confident[:,None]
        else:credit=p
        n[i,:,a]+=credit;s[i,:,a]+=credit*y[:,None];cn[i,a]+=1;cs[i,a]+=y
        proposal=(pn>=.60)&(cn.sum(1)>=8);qualified+=proposal
        for row in np.flatnonzero(proposal):
            bf=None
            if gate:
                values=[float((acc[row,:K[row]]-prefix[(t+1-w)%(length+1),row,:K[row]]).min())
                        for w in widths if age[row]>=w]
                if not values or max(values)<=math.log(T):continue
                bf=max(values)
            dest=K[row]
            if dest==capacity:
                dest=int(p[row].argmin());pn[row]+=p[row,dest];evictions[row].append(t)
            else:K[row]+=1
            n[row,dest]=cn[row];s[row,dest]=cs[row];p[row,dest]=pn[row];pn[row]=0
            cn[row]=0;cs[row]=0
            births[row].append(dict(round=t,slot=int(dest),log_bf=bf))
            if gate:age[row]=0
    return [dict(final_library=int(K[h]),promotions=len(births[h]),evictions=len(evictions[h]),
                 promotion_events=births[h],eviction_rounds=evictions[h],candidate_eligible_rounds=int(qualified[h]),
                 confident_update_rounds=int(gated_updates[h]) if gate else T,
                 effective_counts=n[h,:K[h]].tolist(),prototype_means=((1+s[h,:K[h]])/(2+n[h,:K[h]])).tolist(),
                 recurrence_hazard=float(rec[h]),novelty_hazard=float(nov[h])) for h in i]


def esms(env,M):
    """Contiguous dyadic tests, early rejection or confirmation against all active arms."""
    T,N,A=env.T,env.n,env.A;i=env.row;rng=np.random.default_rng([9711,A])
    active=np.zeros((N,A),bool);active[i,rng.integers(A,size=N)]=True
    p=active.astype(float);sizes=2**np.arange(T.bit_length())
    launch=np.minimum(1/(2*math.log2(T)),np.sqrt(M*A/(sizes*T)))
    # Draw the largest successful scale at idle times, including the no-start outcome.
    prob=launch*np.r_[np.cumprod((1-launch)[::-1])[::-1][1:],1.]
    cumulative=np.cumsum(prob)
    candidate=np.full(N,-1,int);limit=np.zeros(N,int);progress=np.zeros(N,int)
    counts=np.zeros((N,A),int);success=np.zeros_like(counts);n_c=np.zeros(N,int);s_c=np.zeros(N,int)
    tie=rng.random((N,A))*1e-9
    admitted=[[] for _ in i];blocks=np.zeros(N,int);early=blocks.copy();sentinel=blocks.copy()
    logterm=math.log(4*A*T)
    for t in range(T):
        K=active.sum(1);scale=np.searchsorted(cumulative,rng.random(N))
        begin=(candidate<0)&(K<A)&(scale<len(sizes));hh=np.flatnonzero(begin)
        if len(hh):
            candidate[hh]=np.where(~active[hh],rng.random((len(hh),A)),-1).argmax(1)
            limit[hh]=2*sizes[scale[hh]];progress[hh]=0;counts[hh]=0;success[hh]=0
            n_c[hh]=0;s_c[hh]=0;blocks+=begin
        testing=candidate>=0;challenger=testing&(progress%2==0);reference=testing&~challenger
        a=sampling(p,rng.random(N))
        if reference.any():
            h=np.flatnonzero(reference)
            a[h]=np.where(active[h],counts[h]+tie[h],np.inf).argmin(1)
        a[challenger]=candidate[challenger];y=env.pull(t,a)
        share,eta=fs_rates(K,env.L,T);fs_update(p,a,y,active,share,eta,~testing)
        n_c+=challenger;s_c+=challenger*y
        h=i[reference];counts[h,a[h]]+=1;success[h,a[h]]+=y[h]
        progress+=testing;sentinel+=testing
        if len(h):
            z=counts[h];rad=np.sqrt(.5*logterm/np.maximum(1,z));est=success[h]/np.maximum(1,z)
            rad=np.where(z>0,rad,np.inf)
            cmean=s_c[h]/n_c[h];crad=np.sqrt(.5*logterm/n_c[h])
            lo=np.where(active[h],est-rad,-np.inf).max(1)
            hi=np.where(active[h],est+rad,-np.inf).max(1)
            reject=cmean+crad<lo;accept=cmean-crad>hi
            for row in h[accept]:
                arm=int(candidate[row]);active[row,arm]=True
                p[row]=active[row]/active[row].sum()
                admitted[row].append(dict(round=t,arm=arm))
            early[h]+=(accept|reject)&(progress[h]<limit[h])
            candidate[h[accept|reject]]=-1
        candidate[testing&(progress>=limit)]=-1
    return [dict(admissions=admitted[h],sentinel_blocks=int(blocks[h]),sentinel_rounds=int(sentinel[h]),
                 early_stops=int(early[h]),final_active=np.flatnonzero(active[h]).tolist(),
                 promotions=None,evictions=None) for h in i]


def recovery(mu,diag):
    estimates=np.asarray(diag['prototype_means']);support=np.unique(mu.argmax(1))
    cost=np.max(np.abs(mu[:,None,support]-estimates[None,:,support]),axis=2)
    def match(matrix):
        row,col=linear_sum_assignment(matrix)
        return dict(pairs=[[int(r),int(c),float(cost[r,c])] for r,c in zip(row,col)],
                    recovered=int((cost[row,col]<=.15).sum()),total=len(mu))
    return dict(optimal_arm_union=support.tolist(),cost_matrix=cost.tolist(),
                threshold_first=match(cost+(len(mu)+1)*(cost>.15)),minimum_sum=match(cost))


def discovery(actions,dur,diag):
    # Zero-based latency. A behavioral discovery is certified only at the
    # END of the first within-excursion 20-round window with >=16 secret pulls.
    start=int(dur[0]);length=int(dur[1]);secret=(actions[start:start+length]==1)
    ix=np.flatnonzero(secret);prefix=np.r_[0,np.cumsum(secret)]
    hit=np.flatnonzero(prefix[20:]-prefix[:-20]>=16)
    adoption=int(hit[0]+19) if len(hit) else None
    events=diag.get('admissions',[])
    return dict(arrival_round=start,excursion_length=length,first_pull_delay=int(ix[0]) if len(ix) else None,
                sustained_adoption_delay=adoption,censored=adoption is None,
                restricted_delay=length if adoption is None else adoption,
                first_excursion_secret_pulls=int(secret.sum()),
                first_excursion_secret_pull_bits_little_endian=np.packbits(secret,bitorder='little').tobytes().hex(),
                secret_admission_round=next((e['round'] for e in events if e['arm']==1),None),
                scope='first novel excursion')


def run(job):
    exp,A,name=job;start=time.monotonic();cpu=time.process_time()
    worlds=WORLDS[exp,A];mu=MEANS[exp,A];M=len(mu);T=int(worlds[0]['dur'].sum())
    env=prior.Bandit(A,T,worlds);opt=np.unique(mu.argmax(1)).tolist()
    if name==PROTO:diag=oracle_mts(env,mu)
    elif name in (ALL,ORACLE,'Known-5-FS','Dedup-opt-FS'):
        support=list(range(A)) if name==ALL else opt.copy()
        if name=='Known-5-FS':
            support.extend([a for a in range(A) if a not in support][:max(0,5-len(support))])
        diag=fixedshare(env,support)
    elif name=='GLR-UCB':diag=prior.glr(env)
    elif name=='SW-UCB':diag=prior.sw(env)
    elif name==ESMS:diag=esms(env,M)
    else:diag=mts(env,M,name in (DOUBLE,CONS),name in (GATED,CONS))
    assert env.round==T
    rows=[]
    for h,w in enumerate(worlds):
        seq=w['seq'];dur=w['dur'];a=env.actions[:,h];states=np.repeat(seq,dur)
        seg=np.repeat(np.arange(len(seq)),dur);best=mu.argmax(1)
        losses=mu[states,best[states]]-mu[states,a];split=T//2
        by=np.bincount(seg*A+a,minlength=len(seq)*A).reshape(-1,A)
        late=np.bincount(states[split:]*A+a[split:],minlength=M*A).reshape(M,A)
        check=(by*(mu[seq,best[seq]][:,None]-mu[seq])).sum(1)
        assert np.allclose(check,np.add.reduceat(losses,np.r_[0,np.cumsum(dur)[:-1]]))
        row=dict(exp=exp,A=A,M=M,T=T,L=len(seq)-1,mode=w['mode'],seed=w['seed'],method=name,
                 regret=float(losses.sum()),late_regret=float(losses[split:].sum()),segment_regret=check.tolist(),
                 segment_pulls=by.tolist(),late_state_pulls=late.tolist(),diagnostics=diag[h])
        if 'prototype_means' in diag[h]:row['recovery']=recovery(mu,diag[h])
        if w['mode']==LATE:
            row['discovery']=discovery(a,dur,diag[h])
            row['discovery']['first_excursion_regret']=float(check[1])
        rows.append(row)
    return rows,dict(exp=exp,A=A,method=name,seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu)


def summary(rows):
    result={}
    for exp in (1,2,3):
        data=[r for r in rows if r['exp']==exp];result[str(exp)]={}
        for mode in sorted({r['mode'] for r in data}):
            rs=[r for r in data if r['mode']==mode];ms={}
            for method in sorted({r['method'] for r in rs}):
                by={}
                for A in sorted({r['A'] for r in rs}):
                    vs=sorted([r for r in rs if r['method']==method and r['A']==A],key=lambda r:r['seed'])
                    col=dict(mean_regret=st.mean(v['regret'] for v in vs),mean_late=st.mean(v['late_regret'] for v in vs),
                             regrets=[v['regret'] for v in vs])
                    if 'recovery' in vs[0]:
                        col.update(mean_recovered=st.mean(v['recovery']['threshold_first']['recovered'] for v in vs),
                                   mean_promotions=st.mean(v['diagnostics']['promotions'] for v in vs),
                                   mean_evictions=st.mean(v['diagnostics']['evictions'] for v in vs))
                    if mode==LATE:
                        ds=[v['discovery'] for v in vs]
                        col.update(discovered=sum(not z['censored'] for z in ds),
                            restricted_delay=st.mean(z['restricted_delay'] for z in ds),
                            delays=[z['sustained_adoption_delay'] for z in ds],first_pull=[z['first_pull_delay'] for z in ds],
                            opportunity_regret=st.mean(z['first_excursion_regret'] for z in ds))
                    by[str(A)]=col
                sizes=sorted(map(int,by));slope=None if len(sizes)==1 else float(np.polyfit(
                    np.log(sizes),np.log([by[str(K)]['mean_regret'] for K in sizes]),1)[0])
                ms[method]=dict(by_A=by,slope=slope)
            result[str(exp)][mode]=ms
    return result


def checks():
    q=np.array([[.62,.83],[.63,.40]])
    cost=recovery(q,dict(prototype_means=q[::-1].tolist()))
    assert cost['threshold_first']['recovered']==2
    assert discovery(np.r_[np.zeros(20,int),np.ones(20,int)],np.array([20,20]),{})['sustained_adoption_delay']==19
    assert discovery(np.zeros(40,int),np.array([20,20]),{})['censored']


def main():
    global WORLDS,MEANS
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true')
    p.add_argument('--workers',type=int,default=5);p.add_argument('--workdir',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args();start=time.monotonic();checks()
    WORLDS,MEANS=setup(args.smoke,args.workdir/'results_wa1_bandits.json')
    methods={1:[PROTO,ORACLE,ALL,'GLR-UCB',SINGLE,CONS],
             2:['GLR-UCB','SW-UCB',ALL,SINGLE,CONS,ESMS,ORACLE],
             3:[SINGLE,DOUBLE,GATED,CONS,ESMS,'Known-5-FS','Dedup-opt-FS']}
    jobs=[(e,A,p) for e,A in sorted(WORLDS,key=lambda v:-v[1]) for p in methods[e]]
    rows=[];timing=[]
    pool=mp.get_context('fork').Pool(args.workers)
    try:
        iterator=pool.imap_unordered(run,jobs)
        for _ in jobs:
            batch,stat=iterator.next(timeout=max(1,295-(time.monotonic()-start)))
            rows.extend(batch);timing.append(stat)
            print(stat['exp'],stat['A'],stat['method'],round(stat['seconds'],2),'s',flush=True)
        pool.close();pool.join()
    except BaseException:
        pool.terminate();pool.join();raise
    structure=[]
    for (exp,A),world in WORLDS.items():
        mu=MEANS[exp,A];info={}
        if exp==1:
            assert all(len(np.unique(mu[:,a]))==len(mu) for a in range(A))
            # Average KL from a uniform label prior to its one-pull mixture.
            mix=mu.mean(0)
            kl=(xlogy(mu,mu/mix)+xlogy(1-mu,(1-mu)/(1-mix))).mean(0)
            info=dict(exact_cover_m=1,best_uniform_prior_one_pull_information_nats=float(kl.max()))
        structure.append(dict(exp=exp,A=A,means=mu.tolist(),info=info,streams=[dict(seed=w['seed'],
            scenario=w['mode'],durations=w['dur'].tolist(),regimes=w['seq'].tolist()) for w in world]))
    result=dict(smoke=args.smoke,seeds=SEEDS[:1] if args.smoke else SEEDS,rows=rows,structure=structure,
                summary=summary(rows),timing=timing,python=platform.python_version(),numpy=np.__version__,
                elapsed_s=time.monotonic()-start)
    out=args.workdir/('smoke_wa1_theory_stress.json' if args.smoke else 'results_wa1_theory_stress.json')
    prior.write(out,result);print('completed',len(rows),'trajectories',round(result['elapsed_s'],2),'s',flush=True)


if __name__=='__main__':main()

