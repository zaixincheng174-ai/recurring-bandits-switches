"""Rebuild Tier 2 reward tables from source and check paired trial accounting and estimates."""
import argparse
import base64
import itertools
import json
import math
import multiprocessing as mp
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / 'data'
sys.path.insert(0, str(ROOT.parent / 'tier1'))
from verify_tier1 import check_glr
from pilot_wa1_theory_stress import mts as reference_mts

TWO = 'Two-rate-mTS'
SINGLE = 'Tuned-single-mTS'
DEFAULT = 'Online-mTS'
SEVEN = 'Tuned-two-mTS-matched7'
NINE = 'Tuned-two-mTS-full9'
BASES = (SINGLE, DEFAULT, 'GLR-klUCB', 'Dedup-opt-FS')
SINGLES = ('0.25M', '0.5M', 'M', 'sqrt(ML)', '0.5L', 'L', '2L')
TWOS = tuple(itertools.product((.5, 1., 2.), repeat=2))
NAMES = {'movielens': 'MovieLens', 'kuairec': 'KuaiRec'}


def read(path):
    return json.loads(path.read_text())


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-10)


def movie_matrix(table):
    path = DATA / 'ml-20m/ml-20m/ratings.csv'
    counts = Counter()
    n = 0
    for batch in pd.read_csv(path, usecols=['movieId'], chunksize=500000):
        counts.update(batch.movieId.value_counts().to_dict())
        n += len(batch)
    ids = sorted(counts, key=lambda a: (-counts[a], a))[:200]
    assert n == table['raw_n'] == 20000263
    assert ids == table['item_ids'] and [counts[a] for a in ids] == table['popularity']
    chunks = [b.loc[b.movieId.isin(ids)] for b in pd.read_csv(path,
              usecols=['userId', 'movieId', 'rating'], chunksize=500000)]
    frame = pd.concat(chunks, ignore_index=True)
    eligible = frame.userId.value_counts()
    people = sorted(eligible[eligible >= 80].index)
    assert people == table['user_ids'] and len(people) == table['eligible_n']
    data = frame.loc[frame.userId.isin(people)].pivot(index='userId',columns='movieId',values='rating')
    x = data.loc[people, ids].to_numpy()
    mask = np.isfinite(x)
    assert mask.sum() == table['observed_top_ratings']
    assert mask.sum(axis=1).min() == table['minimum_observed_per_user']
    avg = np.nanmean(x, axis=0)
    close(avg, table['clustering_only_imputation'])
    return np.where(mask, x, avg), mask, x >= 4.


def kuai_matrix(table):
    path = DATA / 'kuairec_small.parquet'
    data = pq.read_table(path, columns=['user_id', 'video_id', 'watch_ratio', 'synthetic'],use_threads=False)
    user = data['user_id'].cast(pa.int32()).to_numpy()
    video = data['video_id'].cast(pa.int32()).to_numpy()
    ratios = data['watch_ratio'].cast(pa.float64()).to_numpy()
    assert data.num_rows == table['raw_n'] == 4676570
    assert not np.any(data['synthetic'].to_numpy()) and np.isfinite(ratios).all()
    users, ui = np.unique(user, return_inverse=True)
    codes, vi = np.unique(video, return_inverse=True)
    assert users.tolist() == table['user_ids'] and (len(users),len(codes)) == (1411,3327)
    x = np.full((len(users),len(codes)), np.nan)
    x[ui, vi] = ratios
    observed = np.isfinite(x)
    assert len(user)-observed.sum() == table['duplicate_interactions'] == 0
    assert (~observed).sum() == table['missing_pairs']
    complete = np.flatnonzero(observed.all(0))
    var = x[:, complete].var(0)
    rank = np.lexsort((codes[complete], -var))
    assert len(complete) == table['complete_videos']
    assert codes[complete[rank]].tolist() == table['complete_video_ids']
    close(var[rank], table['complete_watch_variances'])
    idx = complete[rank[:100]]
    assert codes[idx].tolist() == table['item_ids'] and observed[:,idx].all()
    assert observed[:,idx].sum() == table['selected_rows']
    y = x[:,idx] >= 1.
    close(y.var(0),table['selected_binary_variance'])
    return y.astype(float), observed[:, idx], y


def check_table(ds, table):
    x, observed, engaged = (movie_matrix if ds=='movielens' else kuai_matrix)(table)
    for m, tab in table['tables'].items():
        g = np.array(tab['cluster_by_user'])
        km = tab['kmeans']
        assert km['seed'] == 1729 and km['starts'] == 5
        centers = np.stack([x[g==i].mean(0) for i in range(int(m))])
        close(centers,km['centers'])
        assert np.array_equal(cdist(x,centers,'sqeuclidean').argmin(1),g)
        assert np.bincount(g).tolist()==tab['cluster_sizes']
        close(((x-centers[g])**2).sum(),km['inertia'])
        n = np.stack([observed[g==i].sum(0) for i in range(int(m))])
        s = np.stack([engaged[g==i].sum(0) for i in range(int(m))])
        assert n.tolist()==tab['observations'] and s.tolist()==tab['successes'] and n.min()>0
        p=s/n
        close(p,tab['means'])
        for a, di in tab['diagnostics'].items():
            k=int(a)
            v=p[:,:k]
            opts=v.argmax(1)
            assert int(n[:,:k].min())==di['min_cell_count'] and opts.tolist()==di['optimum_ranks']
            ids=np.array(table['item_ids'])
            assert ids[opts].tolist()==di['optimum_ids'] and len(set(opts))==di['distinct_optima']
            assert [ids[:k][row==row.max()].tolist() for row in v]==di['all_optimal_ids']
            gap=v.max(1)-np.partition(v,-2,axis=1)[:,-2]
            close(gap,di['gaps'])
            close([gap.min(),np.median(gap),gap.max()],di['gap_min_median_max'])
    print('verified source counts, selection, k-means centers, observed proportions and all diagnostic arm sets:',ds,flush=True)


def check_streams(z):
    T=z['horizon']; occ={}
    for tag,stream in z['streams'].items():
        m,l,mode,seed=tag.split('/');M,L=int(m),int(l)
        d=np.array(stream['durations']);seq=np.array(stream['regimes']);fork=L//2
        assert d.size==L+1==seq.size and d.min()>0 and d.sum()==T
        assert seq.min()==0 and seq.max()==M-1 and np.bincount(seq,minlength=M).min()>=2
        assert (seq[1:]!=seq[:-1]).all() and d[:fork].sum()==T//2
        if mode=='open':
            assert len(set(seq[:fork]))==M-2 and seq[fork] not in seq[:fork]
            assert np.bincount(seq[fork:],minlength=M).min()>=2
        occ[tag]=[np.bincount(v,weights=w,minlength=M) for v,w in ((seq,d),(seq[fork:],d[fork:]))]
    return occ


def check_rows(run,seeds,p,occupancies):
    M,A=p.shape
    assert [r['seed'] for r in run['rows']]==seeds and run['seconds']>0 and run['cpu_s']>0
    for r in run['rows']:
        mats=[]
        for j,(field,f) in enumerate((('state_pulls','regret'),('late_pulls','late_regret'))):
            n=np.array(r[field]);mats.append(n)
            assert n.shape==(M,A) and n.min()>=0 and np.issubdtype(n.dtype,np.integer)
            close(n.sum(1),occupancies[r['seed']][j])
            close(np.dot(n.sum(1),p.max(1))-(n*p).sum(),r[f])
        assert (mats[0]>=mats[1]).all()
        if 'diagnostics' not in r:continue
        dg=r['diagnostics']
        if 'known_actions' in dg:
            allowed=dg['known_actions'];idx=np.unique(p.argmax(1))
            assert set(idx).issubset(allowed) and len(set(allowed))==len(allowed)
            assert mats[0][:,allowed].sum()==mats[0].sum()
            lim={'Dedup-opt-FS':len(idx),'Known-M-FS':M,'All-arm-FS':A}[run['parameters'][0]]
            assert lim==len(allowed)
        if run['parameters'][0]!='mts':
            assert 'recovery' not in r
            continue
        _,rec,nov,C=run['parameters']
        assert (rec,nov,C)==(dg['recurrence_hazard'],dg['novelty_hazard'],dg['capacity'])
        n=dg['final_library']
        assert n==1+dg['promotions']-dg['evictions'] and 1<=n<=C
        assert 0<=dg['late_evictions']<=dg['evictions'] and 0<=dg['late_promotions']<=dg['promotions']
        fit=r['recovery'];proto=np.array(dg['prototype_means']);idx=np.unique(p.argmax(1))
        assert proto.shape==(n,A) and ((proto>=0)&(proto<=1)).all() and idx.tolist()==fit['support']
        dist=cdist(p[:,idx],proto[:,idx],metric='chebyshev')
        rr,cc=linear_sum_assignment((dist>.15)*1000.+dist)
        pairs=fit['assignments']
        assert len(pairs)==min(M,n) and len({q[0] for q in pairs})==len(pairs)==len({q[1] for q in pairs})
        close([dist[i,j] for i,j,_ in pairs],[dd for i,j,dd in pairs])
        assert sum(dd<=.15 for _,_,dd in pairs)==int((dist[rr,cc]<=.15).sum())==fit['matched']
        assert fit['M']==M


def check_stat(z,v,draws):
    assert len(v)==draws.shape[1]
    close(z['mean'],np.mean(v))
    if len(v)>1:close(z['sample_sd'],np.std(v,ddof=1))
    else:assert z['sample_sd'] is None
    close(z['ci95'],np.percentile(v[draws].mean(1),[2.5,97.5]))


def check_summary(c,draws):
    assert set(c['summary'])==set(c['methods'])
    for name,idx in c['methods'].items():
        rows=c['runs'][idx]['rows']
        for f,s in c['summary'][name].items():
            if f in ('regret','late_regret'):values=[r[f] for r in rows]
            elif 'recovery' not in rows[0]:
                assert s is None
                continue
            elif f=='recovered': values=[r['recovery']['matched'] for r in rows]
            else:values=[r['diagnostics'][f] for r in rows]
            check_stat(s,np.array(values),draws)


def check_diff(z,a,b,draws):
    for f in ('regret','late_regret'):
        s=z[f];x=np.array([r[f] for r in a['rows']]);y=np.array([r[f] for r in b['rows']])
        close(x-y,s['paired_values'])
        check_stat(s,x-y,draws)
        assert (x<y).sum()==s['wins'] and np.min(y)>0
        close(x.mean()/y.mean(),s['ratio'])
        close(np.percentile(x[draws].sum(1)/y[draws].sum(1),[2.5,97.5]),s['ratio_ci95'])


def check_choices(c,mark,M,L,T,train,p,occ):
    from statistics import mean
    val=c['validation'];extra='two_full9' in mark
    rates=dict(zip(SINGLES,(.25*M,.5*M,M,math.sqrt(M*L),.5*L,L,2*L)))
    expected={k:['mts',v/T,v/T,max(8,M)] for k,v in rates.items()}
    labels={(x,y):f'{x:g}x/{y:g}x' for x,y in TWOS}
    if extra:expected.update({name:['mts',x*L/T,y*M/T,max(8,M)] for (x,y),name in labels.items()})
    assert set(val)==set(expected)
    for k,run in val.items():
        assert run['parameters']==expected[k]
        check_rows(run,train,p,occ)
    avg=lambda k:mean(r['regret'] for r in val[k]['rows'])
    assert min(SINGLES,key=avg)==mark['single']
    method=lambda k:c['runs'][c['methods'][k]]['parameters']
    assert c['choices']==mark and method(SINGLE)==expected[mark['single']]
    assert method(DEFAULT)==expected['L'] and method(TWO)==['mts',L/T,M/T,max(8,M)]
    if extra:
        assert mark['two_full9']==min(labels.values(),key=avg)
        seven=[v for pair,v in labels.items() if pair not in ((.5,2.),(2.,.5))]
        assert mark['two_matched7']==min(seven,key=avg)
        assert method(SEVEN)==expected[mark['two_matched7']] and method(NINE)==expected[mark['two_full9']]


def replay_two_rate(z):
    """Replay one headline case with the previous pilot's mTS and freshly generated rewards."""
    from types import SimpleNamespace
    seeds=z['test_seeds']
    T=z['horizon']
    p=np.array(z['table']['tables']['5']['means'])[:,:100]
    paths=[z['streams'][f'5/200/open/{s}'] for s in seeds]
    x=np.stack([np.repeat(v['regimes'],v['durations']) for v in paths])
    rng=[np.random.default_rng([s,90013]) for s in seeds]
    arms=np.empty((len(seeds),T),np.uint8)
    ix=np.arange(len(seeds))
    rewards=None
    def pull(t,a):
        nonlocal rewards
        if t%256==0:
            width=min(256,T-t)
            rewards=np.stack([gen.random((width,200),dtype=np.float32) for gen in rng])
        arms[:,t]=a
        return (rewards[ix,t%256,a]<p[x[:,t],a]).astype(int)
    env=SimpleNamespace(n=len(seeds),A=100,T=T,row=ix,L=np.full(len(seeds),200),pull=pull)
    diagnostics=reference_mts(env,5,True,False)
    c=z['cases']['movielens/5/100/200/open']
    rows=c['runs'][c['methods'][TWO]]['rows']
    for h,(r,dg) in enumerate(zip(rows,diagnostics,strict=True)):
        for start,field in [(0,'state_pulls'),(T//2,'late_pulls')]:
            n=np.bincount(100*x[h,start:]+arms[h,start:],minlength=500)
            assert n.reshape(5,100).tolist()==r[field]
        actual=r['diagnostics']
        for k in ('final_library','promotions','evictions','prototype_means'):
            close(dg[k],actual[k])
        assert actual['late_promotions']==sum(e['round']>=T//2 for e in dg['promotion_events'])
        assert actual['late_evictions']==sum(t>=T//2 for t in dg['eviction_rounds'])
    print('replayed all MovieLens M=5 A=100 L=200 open two-rate actions through the earlier mTS implementation; pull counts, final means and promotion/eviction counts match',flush=True)


def verify(prefix,raw_check):
    smoke=prefix=='smoke';mode='smoke' if smoke else 'full'
    result={ds:read(ROOT/f'{prefix}_t2_{ds}.json') for ds in (*NAMES,'ablations')}
    z0=result['movielens'];T=2500 if smoke else 100000
    train=[2101] if smoke else [2101,2102,2103];test=[1101] if smoke else list(range(1101,1111))
    lock=read(ROOT/f'.{mode}/validation_lock.json')
    assert lock['heldout_seeds']==test and lock['validation_seeds']==train and set(test).isdisjoint(train)
    log=(ROOT/f'{mode}_tier2.log').read_text()
    assert 'exit_code=0' in log and log.index('validation lock committed '+lock['utc'])<log.index('test started')
    draws=np.random.default_rng(82911).integers(len(test),size=(10000,len(test)))
    occ=check_streams(z0);assert z0['streams']==result['kuairec']['streams']
    assert len(occ)==6*(len(test)+len(train))
    keys=set(lock['choices']);assert len(keys)==26
    nval=ntest=0
    for ds in NAMES:
        z=result[ds];table=z['table']
        if raw_check:check_table(ds,table)
        Agrid=[10,25,50,100]+([200] if ds=='movielens' else [])
        expected={(M,A,L,s) for M,A,L in [(5,a,200) for a in Agrid]+[(5,100,50),(8,100,200)] for s in ('open','closed')}
        assert set(z['cases'])=={'/'.join(map(str,(ds,*key))) for key in expected}
        for tag,c in z['cases'].items():
            _,m,a,l,scenario=tag.split('/');M,A,L=map(int,(m,a,l))
            assert tag in keys
            p=np.array(table['tables'][m]['means'])[:,:A]
            subset={s:occ[f'{M}/{L}/{scenario}/{s}'] for s in test+train}
            check_choices(c,lock['choices'][tag],M,L,T,train,p,subset)
            nval+=len({tuple(z['parameters']) for z in c['validation'].values()})
            main=c['methods'];runs=c['runs'].copy()
            regular=set(BASES)|{TWO,'SW-UCB','MASTER-UCB','All-arm-FS','Known-M-FS','Known-prototype-mTS'}
            head=(A,L)==(100,200)
            assert set(main)==regular|({SEVEN,NINE,'VMAT-Lite'} if head else set())
            check_summary(c,draws)
            diffs={k:(TWO,k) for k in BASES}
            if head:diffs.update(tuned7_vs_single=(SEVEN,SINGLE),tuned9_vs_single=(NINE,SINGLE))
            assert set(c['contrasts'])==set(diffs)
            for k,(lo,hi) in diffs.items():check_diff(c['contrasts'][k],runs[main[lo]],runs[main[hi]],draws)
            if head:
                ab=result['ablations']['cases'][tag]
                opts={f'miss/{x:g}/{y:g}':['mts',x*L/T,y*M/T,max(8,M)] for x in (.25,1,4) for y in (.5,1,2)}
                for cap in (5,8,16):
                    for name,k in (('two',TWO),('single',SINGLE)):
                        opts[f'cap/{cap}/{name}']=runs[main[k]]['parameters'][:3]+[cap]
                assert set(opts)==set(ab['methods'])
                for k,params in opts.items():
                    run=ab['runs'][ab['methods'][k]]
                    assert run['parameters']==params
                    check_diff(ab['vs_default_two'][k],run,runs[main[TWO]],draws)
                for k in runs.keys() & ab['runs'].keys():assert runs[k]==ab['runs'][k]
                runs.update(ab['runs']);check_summary(ab,draws)
            for run in runs.values():check_rows(run,test,p,subset)
            ntest+=len(runs)
    assert len(result['ablations']['cases'])==8
    for z in result.values():
        assert z['smoke']==smoke and z['horizon']==T and z['bootstrap_seed']==82911 and z['bootstrap_draws']==10000
        assert z['test_seeds']==test and z['validation_seeds']==train and z['validation_lock_utc']==lock['utc']
        assert (nval,ntest)==(z['unique_validation_batches'],z['unique_test_batches'])
    resets=check_glr(ROOT/f'.{mode}')
    replay_two_rate(z0)
    print(f'{mode}: 26 main and 8 ablation settings, {nval*len(train)} validation and {ntest*len(test)} held-out trajectories; checked counts, hazards, locks, recovery, CIs, and independent GLR reference ({resets} resets)',flush=True)
    return result,draws


def replay_stationary_case(job):
    tag, rows, means, streams, seeds = job
    M,A = means.shape
    states = np.stack([np.repeat(s['regimes'],s['durations']) for s in streams])
    lanes = np.arange(len(seeds))
    actions = np.stack([np.frombuffer(zlib.decompress(base64.b64decode(r['actions'],validate=True)),
                                      np.uint8) for r in rows])
    assert actions.shape==states.shape==(10,100000) and int(actions.max())<A, tag
    success = np.zeros((len(seeds),A),dtype=int)
    failure = np.zeros_like(success)
    feedback_rng = [np.random.default_rng([s,90013]) for s in seeds]
    policy_rng = np.random.default_rng([34211,A,4])
    for start in range(0,states.shape[1],1024):
        width=min(1024,states.shape[1]-start)
        coins=np.stack([rng.random((width,200),dtype=np.float32) for rng in feedback_rng])
        picks=np.empty((width,len(seeds)),dtype=np.uint8)
        for j in range(width):
            a=policy_rng.beta(success+1,failure+1).argmax(axis=1)
            picks[j]=a
            y=coins[lanes,j,a]<means[states[:,start+j],a]
            success[lanes,a]+=y
            failure[lanes,a]+=~y
        assert np.array_equal(picks.T,actions[:,start:start+width]), (tag,start)
    for i,row in enumerate(rows):
        assert row['alpha']==(1+success[i]).tolist() and row['beta']==(1+failure[i]).tolist()
        codes=states[i]*A+actions[i]
        gaps=means.max(1)[states[i]]-means[states[i],actions[i]]
        for field,counts,start in [('regret','state_pulls',0),('late_regret','late_pulls',50000)]:
            assert np.bincount(codes[start:],minlength=M*A).reshape(M,A).tolist()==row[counts]
            close(gaps[start:].sum(),row[field])
    return len(rows)


def verify_stationary(result,draws):
    z=read(ROOT/'results_t2_stationary_ts.json')
    seeds=list(range(1101,1111))
    assert z['test_seeds']==seeds and z['horizon']==100000
    assert z['bootstrap_draws']==10000 and z['bootstrap_seed']==82911
    jobs=[]
    for ds in NAMES:
        data=result[ds]
        for tag,c in data['cases'].items():
            _,m,a,l,mode=tag.split('/')
            sc=z['cases'][tag];run=sc['run'];two=c['runs'][c['methods'][TWO]]
            assert [r['seed'] for r in run['rows']]==seeds
            p=np.array(data['table']['tables'][m]['means'])[:,:int(a)]
            paths=[data['streams'][f'{m}/{l}/{mode}/{seed}'] for seed in seeds]
            jobs.append((tag,run['rows'],p,paths,seeds))
            for field in ('regret','late_regret'):
                for alias,u in [('stationary',run),('two_rate',two)]:
                    check_stat(sc[alias][field],np.array([r[field] for r in u['rows']]),draws)
            check_diff(sc['contrasts']['stationary_minus_two_rate'],run,two,draws)
            check_diff(sc['contrasts']['two_rate_minus_stationary'],two,run,draws)
    assert len(jobs)==len(z['cases'])==26
    with mp.get_context('fork').Pool(6) as pool:
        assert sum(pool.imap_unordered(replay_stationary_case,jobs))==260
    expected={g:dict(win=0,inconclusive=0,loss=0) for g in ('5','8','combined')}
    miss=z['misspecification']
    assert miss['comparator']==SINGLE and set(miss['cells'])==set(result['ablations']['cases'])
    for tag,c in result['ablations']['cases'].items():
        ds,m,_,_,_=tag.split('/')
        main=result[ds]['cases'][tag];single=main['runs'][main['methods'][SINGLE]]['rows']
        cells=miss['cells'][tag]
        assert set(cells)=={key for key in c['methods'] if key.startswith('miss/')} and len(cells)==9
        for key,s in cells.items():
            sample=c['runs'][c['methods'][key]]['rows']
            assert [r['seed'] for r in sample]==[r['seed'] for r in single]==seeds
            v=np.array([u['regret']-w['regret'] for u,w in zip(sample,single,strict=True)])
            check_stat(s,v,draws);close(s['paired_values'],v)
            lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
            label='win' if hi<0 else 'loss' if lo>0 else 'inconclusive'
            assert s['outcome']==label
            expected[m][label]+=1;expected['combined'][label]+=1
    assert expected==miss['counts'] and [sum(c.values()) for c in expected.values()]==[36,36,72]
    print('stationary TS: independently reproduced all 26,000,000 actions, posterior counts, total and late regret, both contrast directions, and 72 budget-cell classifications',flush=True)
    return z


def summary_text(result, draws, verify_seconds, stationary):
    cs={tag:c for ds in NAMES for tag,c in result[ds]['cases'].items()}
    heads=[t for t in cs if t.split('/')[2:4]==['100','200']]
    primary=[t for t in heads if t.split('/')[1]=='5']
    metrics=('GLR-klUCB','SW-UCB','MASTER-UCB',SINGLE)
    ab=result['ablations']['cases']
    def title(t):
        ds,m,a,l,mode=t.split('/')
        return f'{NAMES[ds]} {mode}'
    def field(c,key,f='regret',what='mean'):
        return c['summary'][key][f][what]
    def vals(c,key,f='regret'):
        return np.array([r[f] for r in c['runs'][c['methods'][key]]['rows']])
    def delta(c,cmp):
        diff=vals(c,TWO)-vals(c,cmp)
        lo,hi=np.percentile(diff[draws].mean(1),[2.5,97.5])
        return diff.mean(),diff.std(ddof=1),lo,hi
    def interval(x):
        return f'[{x[0]:,.1f}, {x[1]:,.1f}]'
    def row(*args):
        lines.append('| '+' | '.join(map(str,args))+' |')
    def table(*cols):
        lines.append('')
        row(*cols)
        row(*['---']*len(cols))
    def section(name,desc=''):
        lines.extend(['','## '+name,''])
        if desc:lines.append(desc)
    win={k:sum(delta(cs[t],k)[3]<0 for t in primary) for k in metrics}
    wide_win=sum(delta(c,SINGLE)[3]<0 for c in cs.values())
    wide_loss=sum(delta(c,SINGLE)[2]>0 for c in cs.values())
    robust=[]
    for t in primary:
        ref=vals(cs[t],SINGLE)
        robust.append(sum(np.quantile((vals(ab[t],name)-ref)[draws].mean(1),.975)<0
                          for name in ab[t]['methods'] if name.startswith('miss/')))
    verdict='Prespecified primary comparison passes' if all(v==4 for v in win.values()) else 'Prespecified primary comparison is mixed'
    # Robustness is reported separately from the directional nominal-rate contrasts.
    lines=['# Tier 2 · Real multi-arm recurring bandits','',
           f'**C4 — {verdict}.** At 100 arms, 200 switches and five regimes, the default two-rate learner beat the validation-tuned single-rate learner with a paired 95% interval below zero in **{win[SINGLE]}/4** dataset/stream settings. The corresponding counts against GLR-klUCB, SW-UCB and MASTER-UCB were {win[metrics[0]]}/4, {win[metrics[1]]}/4 and {win[metrics[2]]}/4. Across all 26 main settings, the default two-rate interval against tuned single-rate was below zero in {wide_win}, above zero in {wide_loss}, and crossed or touched zero in {26-wide_win-wide_loss}. Across the four primary cells the advantage remained significant in {sum(robust)} of 36 budget combinations.',
           '', 'Each run has 100,000 decisions. Regret is the expected cumulative reward lost relative to the best available arm in the current regime. Smaller is better. Δ is default two-rate minus the named comparator. Intervals use 10,000 paired, seed-level percentile bootstrap draws on ten held-out streams. SD is the sample standard deviation.']
    st_cases=stationary['cases']
    two_intervals={tag:c['contrasts']['two_rate_minus_stationary']['regret']['ci95'] for tag,c in st_cases.items()}
    two_wins=sum(hi<0 for lo,hi in two_intervals.values())
    ts_wins=sum(lo>0 for lo,hi in two_intervals.values())
    primary_ts_wins=sum(two_intervals[t][0]>0 for t in primary)
    lines[3:3]=['',f'**Stationary TS wins {primary_ts_wins}/4 primary settings.** Across 26 settings, the total-regret intervals favor stationary TS in {ts_wins}, two-rate mTS in {two_wins}, and include zero in {26-ts_wins-two_wins}. The prespecified comparison and this additional baseline answer different questions. A persistent per-arm posterior can outperform regime-library learning on these tables.']
    section('Primary results','Total and second-half regret, default two-rate against the best single-rate setting chosen on three validation seeds. Both policies start with one library entry.')
    table('Dataset and stream','Two-rate mean ± SD','Tuned single mean ± SD','Paired Δ [95% CI]','Δ SD','Seeds won / 10','Late two / single')
    for t in primary:
        c=cs[t];s=c['contrasts'][SINGLE]['regret']
        row(title(t),f"{field(c,TWO):,.1f} ± {field(c,TWO,what='sample_sd'):,.1f}",
            f"{field(c,SINGLE):,.1f} ± {field(c,SINGLE,what='sample_sd'):,.1f}",
            f"{s['mean']:+,.1f} {interval(s['ci95'])}",f"{s['sample_sd']:,.1f}",s['wins'],
            f"{field(c,TWO,'late_regret'):,.1f} / {field(c,SINGLE,'late_regret'):,.1f}")
    section('Stationary Beta–Bernoulli Thompson sampling','Every arm starts with one prior success and one prior failure. Each round, the policy draws independently from the current arm posteriors, plays the arm with the largest draw and updates that arm with its observed binary reward. Counts persist over all switches. The outcomes are paired to two-rate mTS using the original regime schedules and potential-reward tapes. [Full-precision seed rows, statistics and both contrast directions](results_t2_stationary_ts.json).')
    def st_delta(z):
        lo,hi=z['ci95']
        return f"{z['mean']:+,.3f} [{lo:+,.3f}, {hi:+,.3f}]"
    for field_name,heading in [('regret','Total regret'),('late_regret','Late-half regret (rounds 50,001–100,000)')]:
        lines.extend(['','### '+heading])
        table('Dataset and stream','M','A','L','Stationary TS mean ± SD','Two-rate mean ± SD','TS − two-rate [95% CI]','Two-rate − TS [95% CI]')
        for tag,c in st_cases.items():
            _,m,a,l,_=tag.split('/')
            ts=c['stationary'][field_name];two=c['two_rate'][field_name]
            row(title(tag),m,a,l,f"{ts['mean']:,.3f} ± {ts['sample_sd']:,.3f}",f"{two['mean']:,.3f} ± {two['sample_sd']:,.3f}",
                st_delta(c['contrasts']['stationary_minus_two_rate'][field_name]),st_delta(c['contrasts']['two_rate_minus_stationary'][field_name]))
    section('Paired contrasts at 100 arms and 200 switches','A ratio below one favors default two-rate. The underlying JSONs include every seed difference, SD and paired 95% interval for total and second-half regret.')
    table('Dataset and stream','M','Comparator','Δ mean ± SD','95% CI on Δ','Ratio of mean regrets')
    for t in heads:
        c=cs[t]
        for name in (*BASES,'SW-UCB','MASTER-UCB','Known-M-FS'):
            avg,sd,lo,hi=delta(c,name)
            row(title(t),t.split('/')[1],name,f'{avg:+,.1f} ± {sd:,.1f}',interval((lo,hi)),f'{field(c,TWO)/field(c,name):.3f}')
    section('Every action and switch budget','Default two-rate against validation-tuned single-rate. The right column is the best constant arm’s hindsight pseudo-regret averaged over these ten regime-duration sequences. It quantifies how much reward switching actions could add beyond a static oracle on this table.')
    table('Dataset and stream','M','A','L','Two-rate','Tuned single','Δ [95% CI]','γ* × T','Best constant')
    for t,c in cs.items():
        ds,m,a,l,mode=t.split('/');p=np.array(result[ds]['table']['tables'][m]['means'])[:,:int(a)]
        static=[]
        for seed in result[ds]['test_seeds']:
            path=result[ds]['streams'][f'{m}/{l}/{mode}/{seed}']
            weight=np.bincount(path['regimes'],weights=path['durations'],minlength=int(m))
            static.append((weight[:,None]*(p.max(1)[:,None]-p)).sum(0).min())
        v=c['contrasts'][SINGLE]['regret']
        row(title(t),m,a,l,f'{field(c,TWO):,.1f}',f'{field(c,SINGLE):,.1f}',f"{v['mean']:+,.1f} {interval(v['ci95'])}",c['choices']['single'],f'{np.mean(static):,.1f}')
    reversals=[t for t,c in cs.items() if delta(c,SINGLE)[2]>0]
    for t in reversals:
        ds,m,a,l,mode=t.split('/')
        avg,_,lo,hi=delta(cs[t],SINGLE)
        lines.extend(['',f'Tuned single-rate won on {NAMES[ds]} {mode} with M={m}, A={a} and L={l}. Default two-rate incurred {avg:,.1f} more regret, paired 95% CI {interval((lo,hi))}.'])
    section('Arm selection and optimal-action diversity','MovieLens has 20,000,263 source ratings and 19,876 users with at least 80 distinct ratings among the 200 most-rated movies. Selection uses global rating counts with movie ID breaking ties. K-means uses raw ratings with column means in missing clustering coordinates. Each reward probability uses only observed ratings, counting ratings ≥4.0.')
    ml=result['movielens']['table'];ku=result['kuairec']['table']
    lines.extend(['',f"MovieLens supplied {ml['observed_top_ratings']:,} eligible ratings. KuaiRec supplied {ku['raw_n']:,} distinct interactions across {ku['available_users']:,} users and {ku['available_videos']:,} videos. The source grid has {ku['missing_pairs']:,} missing cells. Of {ku['complete_videos']:,} fully observed videos, we selected the 100 with highest unmodified numeric watch-ratio variance. All {ku['selected_rows']:,} selected entries are observed. Clustering and reward counts use engagement ≥1.0. Both datasets use five k-means++ starts with seed 1729. Every nested A uses the same user partition."])
    table('Dataset','M','A','Min cell count','Canonical optimal IDs by regime','Gap min / median / max','Common optimal IDs')
    for ds,z in ((n,result[n]['table']) for n in NAMES):
        for m,tab in z['tables'].items():
            for a,di in tab['diagnostics'].items():
                common=set.intersection(*(set(q) for q in di['all_optimal_ids']))
                row(NAMES[ds],m,a,di['min_cell_count'],', '.join(map(str,di['optimum_ids'])),
                    ' / '.join(f'{v:.5f}' for v in di['gap_min_median_max']),', '.join(map(str,sorted(common))) or 'none')
    lines.extend(['','At **M=5 and A=100 on KuaiRec**, video 7383 attains the maximum in every cluster. In one cluster videos 5365, 7135 and 7383 tie. Thus a fixed action can achieve exactly zero dynamic pseudo-regret. The two distinct first-ranked optima reflect the deterministic tie rule. Regret reduction here measures learning the reward table and avoiding poor arms. This setting alone cannot establish the value of regime-dependent switching.'])
    section('Library behavior and validation-tuned alternatives','Means over ten test seeds. P/E counts promotions and evictions over the full horizon. Recovery maximizes the number of one-to-one Hungarian matches within 0.15 maximum error on the union of canonical optimal arms, then minimizes distance. At A=100 this evaluates just two coordinates. Several distinct clusters can have similar coordinates.')
    table('Dataset and stream','M','Method','Total','Late','P/E','Late P/E','Recovered / M','Setting')
    for t in heads:
        c=cs[t];m=t.split('/')[1]
        for name,setting in ((DEFAULT,'L, L'),(SINGLE,c['choices']['single']),(TWO,'L, M'),(SEVEN,c['choices']['two_matched7']),(NINE,c['choices']['two_full9'])):
            row(title(t),m,name,f'{field(c,name):,.1f}',f"{field(c,name,'late_regret'):,.1f}",
                f"{field(c,name,'promotions'):.1f}/{field(c,name,'evictions'):.1f}",
                f"{field(c,name,'late_promotions'):.1f}/{field(c,name,'late_evictions'):.1f}",
                f"{field(c,name,'recovered'):.1f} / {m}",setting)
    lines.extend(['','The single-rate grid had seven candidates. The matched two-rate analysis also used seven, excluding multiplier pairs (0.5, 2) and (2, 0.5). The full factorial used all nine and is reported separately. Both grids used the same validation seeds. Across the eight reference settings, matched-seven two-rate beat tuned single-rate with a paired 95% interval below zero in '+str(sum(cs[t]['contrasts']['tuned7_vs_single']['regret']['ci95'][1]<0 for t in heads))+'/8 settings.'])
    section('Fixed-share, oracle and VMAT-Lite reference results','Mean total regret. Known-M FS receives one canonical optimum per cluster, deduplicated and padded to M with the first unused arms in the fixed ranking. Deduplicated FS uses only those canonical optima. Only prototype mTS receives the full true reward table. All oracle actions use bandit feedback without revealed state labels.')
    table('Dataset and stream','M','All-arm FS','Known-M FS','Dedup FS','Known-prototype mTS','VMAT-Lite')
    for t in heads:
        c=cs[t]
        row(title(t),t.split('/')[1],*(f'{field(c,n):,.1f}' for n in ('All-arm-FS','Known-M-FS','Dedup-opt-FS','Known-prototype-mTS','VMAT-Lite')))
    section('Budget misspecification and capacity','Mean total regret on identical held-out streams. Each triple varies the supplied M multiplier across 0.5, 1 and 2 at the indicated L multiplier. Rates use the supplied numerical budgets directly. The single-rate hazard is locked once at reference capacity and held fixed in its capacity ablation.')
    table('Dataset and stream','M','0.25 × L','1 × L','4 × L','Worst / nominal')
    for t in heads:
        c=ab[t]
        groups=[[field(c,f'miss/{x:g}/{y:g}') for y in (.5,1,2)] for x in (.25,1,4)]
        row(title(t),t.split('/')[1],*(' / '.join(f'{v:,.1f}' for v in group) for group in groups),
            f"{np.max(groups)/field(c,'miss/1/1'):.2f}×")
    lines.extend(['', 'Against the locked single-rate comparator, the number of budget settings with a 95% paired interval wholly below zero was '+', '.join(f'{title(t)} {n}/9' for t,n in zip(primary,robust))+'.'])
    miss=stationary['misspecification']
    lines.extend(['','### All 72 budget comparisons','',
        'Each cell compares budgeted two-rate mTS with the validation-tuned single-rate learner on the same ten seeds. A win has its entire total-regret difference interval below zero, a loss has it above zero, and an inconclusive interval includes zero. Each 3 × 3 grid includes the nominal (1, 1) cell.'])
    table('Regimes','Wins','Inconclusive','Losses','Total')
    for group,label in [('5','M = 5'),('8','M = 8'),('combined','Combined')]:
        n=miss['counts'][group];row(label,n['win'],n['inconclusive'],n['loss'],sum(n.values()))
    lines.extend(['','At M = 8 the KuaiRec cells with L̂ = 0.25L and M̂ = 2M both favor tuned single-rate.'])
    table('KuaiRec stream','Mean two-rate minus tuned single regret','Paired 95% CI','Outcome for two-rate')
    for mode in ('closed','open'):
        cell=miss['cells'][f'kuairec/8/100/200/{mode}']['miss/0.25/2'];lo,hi=cell['ci95']
        row(mode,f"{cell['mean']:+,.6f}",f'[{lo:+,.6f}, {hi:+,.6f}]',cell['outcome'])
    table('Dataset and stream','M','Two-rate C=5 / 8 / 16','Tuned single C=5 / 8 / 16')
    for t in heads:
        row(title(t),t.split('/')[1],*(' / '.join(f"{field(ab[t],f'cap/{cap}/{kind}'):,.1f}" for cap in (5,8,16)) for kind in ('two','single')))
    section('Execution and verification','Potential Bernoulli rewards for each seed, round and arm rank are shared across policies. Closed and open schedules have exactly L unannounced switches. Open streams expose M−2 recurring clusters in the first half, introduce a novel cluster at the midpoint, and include both new clusters recurrently in the second half. Table construction is offline. The simulated policies observe only the chosen reward each round, with the designated oracle information above. Main mTS uses capacity max(8,M), an ungated 8-effective-observation promotion rule with posterior probability ≥0.60, and identical updates across hazard choices.')
    meta=result['movielens']
    lines+=['',f"Local CPU, {meta['worker_count']} workers, Python {meta['python']}, NumPy {meta['numpy']}, PyArrow {meta['pyarrow']}. Held-out seeds 1101–1110 and separate validation seeds 2101–2103. Choices were written to [.full/validation_lock.json](.full/validation_lock.json) at {meta['validation_lock_utc']} before test evaluation.",
            '','| Phase | Exit | Wall time |','|---|---:|---:|']
    for mode in ('smoke','full'):
        txt=(ROOT/f'{mode}_tier2.log').read_text()
        ec,wall=re.search(r'exit_code=(\d+) wall_seconds=(\d+)',txt).groups()
        row(f'[{mode} CPU run]({mode}_tier2.log)',ec,wall+' s')
    row('[Independent full verification](verification_tier2.log)','0',f'{verify_seconds:.2f} s to complete all checks')
    lines.extend(['',f"The full run evaluated {meta['unique_validation_batches']} validation configurations × 3 seeds and {meta['unique_test_batches']} distinct test configurations × 10 seeds. Identical configurations referenced by several controls ran once. The independent verifier rereads both source datasets, reconstructs eligibility, video ranking, cluster counts and reward means, and rebuilds total and late regret from regime–arm pull counts for every validation and test trajectory. It checks all tuning choices, library matches, bootstrap summaries and contrasts, plus the compiled GLR kernel against a scalar reference. A second implementation of two-rate mTS replays the ten MovieLens M=5 open-world headline trajectories from fresh random streams, verifying pull counts, final posterior means, promotions and evictions.",
                  '', 'Run from this directory. The runner reuses the checked-in Tier 1 kernel, VMAT-Lite and bandit policy implementations.', '',
                  '```zsh',
                  'export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"',
                  'run_logged() {',
                  '  local log="$1" start code; shift',
                  '  start=$(date +%s); date -u +%FT%TZ > "$log"',
                  '  "$py" -B -u "$@" >> "$log" 2>&1; code=$?',
                  '  echo "exit_code=$code wall_seconds=$(($(date +%s)-start))" >> "$log"',
                  '  return "$code"',
                  '}',
                  'run_logged smoke_tier2.log exp_tier2_real_mab.py --smoke --workers 6 &&',
                  'run_logged full_tier2.log exp_tier2_real_mab.py --workers 6 &&',
                  'run_logged stationary_ts.log exp_tier2_stationary_ts.py --workers 6 &&',
                  'run_logged verification_tier2.log verify_tier2.py',
                  '```','', 'Raw results · [MovieLens](results_t2_movielens.json) · [KuaiRec](results_t2_kuairec.json) · [Ablations](results_t2_ablations.json). The intervals describe stream and reward randomness conditional on these fitted cluster tables.'])
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    start=time.monotonic()
    mode='smoke' if args.smoke else 'results'
    result,draws=verify(mode,True)
    if not args.smoke:
        for ds in NAMES:
            assert result[ds]['table']==read(ROOT/f'smoke_t2_{ds}.json')['table']
        stationary=verify_stationary(result,draws)
        text=summary_text(result,draws,time.monotonic()-start,stationary)
        (ROOT/'TIER2_SUMMARY.md').write_text(text)
    print(f'verification passed in {time.monotonic()-start:.2f} s',flush=True)


if __name__=='__main__':
    main()
