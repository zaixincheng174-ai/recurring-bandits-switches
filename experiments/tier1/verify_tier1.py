"""Independent readback of Tier 1 sufficient statistics and numerical checks."""
from pathlib import Path
from decimal import Decimal,localcontext,ROUND_CEILING
import ctypes
import json
import math
import statistics as st
import numpy as np
from scipy.optimize import brentq,linprog
from scipy.special import xlogy, logsumexp, gammaln
from scipy.stats import rankdata
import exp_tier1_theory as e

ROOT=Path(__file__).resolve().parent
close=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7)
def path(z):
    if z['encoding']=='rle':return np.repeat(z['states'],z['lengths']).astype(int)
    return np.unpackbits(np.frombuffer(bytes.fromhex(z['data']),np.uint8),bitorder='little')[:z['T']].astype(int)


def check_glr(root):
    lib=ctypes.CDLL(str(root/'kl_index_kernel.so'))
    rng=np.random.default_rng(118);T=1500;A=4;L=8
    mu=np.array([[.12,.61,.9,.43],[.94,.3,.05,.7]])
    y=(rng.random((T,A))<mu[(np.arange(T)//105)%2]).astype(np.uint8)
    perm=np.array([2,0,3,1],np.int32);actions=np.empty(T,np.uint8)
    lib.run_glr.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*3
    resets=lib.run_glr(T,A,L,y.ctypes.data,perm.ctypes.data,actions.ctypes.data)
    history=[[] for _ in range(A)];age=0;rr=0;period=math.ceil(A/min(.5,math.sqrt(A*L/T)))
    for t,a in enumerate(actions):
        if age%period<A:assert a==perm[age%period]
        else:
            log=math.log(max(2,age));f=log+3*math.log(max(1.,log));indices=[]
            for z in history:
                n=len(z);s=sum(z)
                if s==n:indices.append(1.);continue
                p=s/n
                def equation(q):return n*(xlogy(p,p/q) if p else 0)+n*xlogy(1-p,(1-p)/(1-q))-f
                hi=np.nextafter(1.,0.)
                indices.append(1. if equation(hi)<=0 else brentq(equation,max(p,1e-16),hi,xtol=1e-14))
            assert indices[a]>=max(indices)-2e-10
        history[a].append(int(y[t,a]));age+=1
        v=np.asarray(history[a]);n=len(v)
        if n<2:continue
        j=np.arange(1,n);u=np.cumsum(v)[:-1]/j;w=(v.sum()-np.cumsum(v)[:-1])/(n-j)
        p=v.mean()
        if 0<p<1:
            kl=lambda z:xlogy(z,z/p)+xlogy(1-z,(1-z)/(1-p))
            if np.max(j*kl(u)+(n-j)*kl(w))>np.log1p(n**1.5/.05):
                rr+=1;history=[[] for _ in range(A)];age=0
    assert resets==rr and rr>0
    return rr


def audit(prefix):
    load=lambda name:json.loads((ROOT/f'{prefix}_t1_{name}.json').read_text())
    a=load('vmat_audit');assert all(a['checks'].values()) and len(a['checks'])==13
    for z in a['feasibility']:
        with localcontext() as ctx:
            ctx.prec=55;A,M,L,T=[z[k] for k in ['A','M','L','T']];m=min(M,L+1)
            lam=100*Decimal(2*A*T).ln();ceil=lambda x:int(x.to_integral_value(rounding=ROUND_CEILING))
            cap=min(A,1+m*(A-1).bit_length()*ceil(10*m*(1+lam)+10*lam));d=ceil(12*lam);d+=int(d%2==0)
            b=1
            while Decimal(b)<160000*(cap+1)*lam:b*=2
            p=(Decimal(m**3*A*b)/T).sqrt();J=ceil(64*m*(lam+2*p*L/A))
            assert close(float(lam),z['lam']) and cap==z['s'] and d==z['d'] and b==z['bmin']
            assert z['formal_J_at_radius_min']==J and z['formal_trigger_rounds']==2*d*b*T.bit_length()*J
            assert z['B']==T/(m**3*(A+L+1)) and not z['eligible_dyadics'] and not z['eligible_trigger_possible']
    count=0;val_count=0;votes=0
    for name in ('compromise','scaling','dec_offset'):
        d=load(name);seeds=d['seeds'];defs=d['definitions'];groups=d['summary']
        lookup={}
        for k,z in defs.items():
            mu=np.array(z['means']);c=z['config'];opt=mu.max(1)
            for sd in seeds:
                w=z['streams'][str(sd)];r=path(w['path'])
                assert len(r)==c['T'] and r.min()>=0 and r.max()<len(mu)
                if c['block']=='B':
                    mid=len(r)//2
                    assert int(np.count_nonzero(np.diff(r[:mid])))==w['first_switches']
                    assert int(np.count_nonzero(np.diff(r[mid-1:])))==c['K']//2
                    if c['mode']=='exact-L':assert np.count_nonzero(np.diff(r))==c['K']-1
                else:assert np.count_nonzero(np.diff(r))==c['K']-1
                lookup[k,sd]=(mu,r)
            if k in d['tuning']:
                val=d['tuning'][k];assert val['selected']==min(val['scores'],key=lambda j:st.mean(val['scores'][j]))
                assert not (set(seeds)&set(d['validation_seeds']))
                for j,counts in val['state_pulls'].items():
                    assert len(counts)==len(d['validation_seeds'])
                    for ix,arr in enumerate(counts):
                        n=np.array(arr);assert n.sum()==c['T'] and close((n*(opt[:,None]-mu)).sum(),val['scores'][j][ix])
                        val_count+=1
        for row in d['runs']:
            k=row['case'];sd=row['seed'];mu,r=lookup[k,sd];z=defs[k];cfg=z['config'];T=len(r);A=mu.shape[1]
            u=mu.max(1)[:,None]-mu
            n=np.array(row['pull_counts']);late=np.array(row['post_pulls'])
            assert np.array_equal(n.sum(1),np.bincount(r,minlength=len(mu)))
            assert np.array_equal(late.sum(1),np.bincount(r[T//2:],minlength=len(mu)))
            total=(n*u).sum();post=(late*u).sum();assert close(total,row['regret']) and close(post,row['post_window'])
            S=row['initial_S'].copy();lo=0;missing=mlate=0.
            spans=row['S_intervals']
            for it,(span,(at,added)) in enumerate(zip(spans,[*row['details'].get('admissions',[]),(T,[])])):
                assert span['start']==lo and span['end']==at and span['size']==len(S)
                visits=np.bincount(r[lo:at],minlength=len(mu));assert np.array_equal(visits,span['visits'])
                miss=mu.max(1)-mu[:,S].max(1);missing+=visits@miss
                if at>T//2:mlate+=np.bincount(r[max(T//2,lo):at],minlength=len(mu))@miss
                S=sorted(set(S).union(added));lo=at
            assert lo==T and S==row['final_S'] and row['peak_size']==max(len(S),max(v['size'] for v in spans))
            assert close(row['missing'],missing) and close(row['tracking'],total-missing)
            assert close(row['post_missing'],mlate) and close(row['post_tracking'],post-mlate)
            di=row['details']
            if row['method']==e.SINGLE:
                h=e.gamma(d['tuning'][k]['selected'],len(mu),cfg['K']-1,T)
                assert close(di['recurrence_hazard'],h) and close(di['novelty_hazard'],h)
            if row['method']==e.TWO:
                assert close(di['recurrence_hazard'],(cfg['K']-1)/T) and close(di['novelty_hazard'],len(mu)/T)
            if row['method']==e.LITE:
                P=z['lite_parameters'];d0=P['d'];lc={};sc={};w=np.ones(A)/A;active={0}
                admissions=[];lt=ht=0;update=0;coins=e.Coins(e.parameters(T,A,2,cfg['K']-1,True),sd+300)
                for t,slot,cand,*counts in di['completed_cell_pull_counts']:
                    par=P['sc'][str(slot)];b=par['b'];assert len(counts)==2*d0 and all(0<=v<=b for v in counts)
                    assert t%P['D']==slot and (t//P['D']+1)%(2*d0*b)==0 and cand not in active
                    cid=t//(2*d0*b*P['D']);assert int(coins.cands[slot][cid])==cand and coins.marks[slot][cid]
                    lv=int(sum(v>b/2 for v in counts[:d0])>d0/2);hv=int(sum(v>b/2 for v in counts[d0:])>d0/2)
                    lt+=lv;ht+=hv;key=slot,cand;lc[key]=lc.get(key,0)+lv;sc[key]=sc.get(key,0)+hv
                    if sc[key]>=par['J']:
                        event=di['updates'][update];assert event['after']==t
                        if update==P['E']:assert event['reason']=='epoch_cap';break
                        H=[i for i in range(A) if lc.get((slot,i),0)>=par['loose_threshold']]
                        assert event['H']==H
                        w[H]*=2;take=[i for i in H if coins.admit[update,i]<min(1.,w[i])]
                        assert take==event['admitted'];active.update(take)
                        if take:admissions.append([t+1,take])
                        update+=1;lc={};sc={}
                assert lt==di['loose'] and ht==di['strict'] and admissions==di['admissions']
                votes+=len(di['completed_cell_pull_counts'])
            if cfg['mode']=='late':
                z=row['late_arrival'];lo=z['onset'];end=lo+z['duration']
                aa=np.unpackbits(np.frombuffer(bytes.fromhex(z['excursion_arm1_bits']),np.uint8),bitorder='little')[:end-lo]
                good=np.flatnonzero(np.convolve(aa,np.ones(20,int),'valid')>=16)
                assert z['delay']==(int(good[0])+19 if len(good) else None)
                assert z['restricted']==(end-lo if not len(good) else z['delay']) and z['censored']==(not len(good))
                assert np.array_equal(np.bincount(r[lo:],minlength=len(mu)),np.sum(z['post_arrival_pulls'],1))
                assert close((np.asarray(z['post_arrival_pulls'])*u).sum(),z['post_arrival_regret'])
                pp=np.array(z['first_excursion_pulls']);assert pp.sum()==end-lo and pp[1]==aa.sum()
                assert close(pp@u[r[lo]],z['first_excursion_regret'])
            count+=1
        for k,methods in groups.items():
            for m,entry in methods.items():
                vs=[r for r in d['runs'] if r['case']==k and r['method']==m]
                assert set(r['seed'] for r in vs)==set(seeds) and len(vs)==len(seeds)
                for f in ('regret','missing','tracking','post_window','post_missing','post_tracking','peak_size'):
                    assert close(np.mean([r[f] for r in vs]),entry[f])
                assert close(np.mean([len(r['final_S']) for r in vs]),entry['final_size'])
                if 'admitted' in entry:
                    assert close(np.mean([len(r['final_S'])-len(r['initial_S']) for r in vs]),entry['admitted'])
                if 'adopted' in entry:
                    assert entry['adopted']==sum(not r['late_arrival']['censored'] for r in vs)
                    for f,f1 in [('restricted_delay','restricted'),('post_arrival','post_arrival_regret')]:
                        assert close(entry[f],np.mean([r['late_arrival'][f1] for r in vs]))
        if name=='scaling':
            for label,methods in d['loglog_slopes'].items():
                gap,mode,axis=label.split('/');K=[8,32,128] if axis=='A' else [17,65,257]
                keys=[f'C/{i}/101/{gap}/{mode}' if axis=='A' else f'C/64/{i}/{gap}/{mode}' for i in K]
                lx=np.log(K)
                for m,s in methods.items():
                    y=np.log([groups[k][m]['regret'] for k in keys])
                    slope=np.sum((lx-lx.mean())*(y-y.mean()))/np.sum((lx-lx.mean())**2)
                    assert close(slope,s)
        if name=='dec_offset':
            cp=[];reg=[]
            logpaths=math.log(sum(4*math.comb(T-1,l)*3**l for l in range(129)))
            assert close(logpaths,d['log_path_count'])
            for lib,obj in d['dec'].items():
                mu=np.array(defs['D/dec/'+lib]['means']);vals=[]
                for q in obj['curve']:
                    u=np.array(q['prior']);p=np.array(q['action_mix']);v=mu[u>0];mix=u@mu
                    C=v.max(1)[:,None]-v-q['lambda_']*(xlogy(v,v/mix)+xlogy(1-v,(1-v)/(1-mix)))
                    # Independently solve the dual max_z min_a z^T C_a.
                    sol=linprog(np.r_[np.zeros(len(v)),-1],A_ub=np.c_[-C.T,np.ones(A:=mu.shape[1])],
                        b_ub=np.zeros(A),A_eq=[np.r_[np.ones(len(v)),0]],b_eq=[1],bounds=[(0,None)]*len(v)+[(None,None)])
                    assert sol.success and abs(-sol.fun-q['D_estimate'])<1e-6 and abs(max(C@p)-q['D_estimate'])<1e-6
                    vals.append(q['lambda_']*q['D_estimate'])
                assert close(max(vals),obj['d0_estimate'])
                cp.append(obj['complexity']);reg.append(obj['mean_regret'])
                assert close(obj['complexity']**2,obj['d0_estimate']*T*d['log_path_count'])
                assert close(obj['mean_regret'],groups['D/dec/'+lib][e.PM]['regret'])
            assert close(np.corrcoef(cp,reg)[0,1],d['correlation']['pearson'])
            assert close(np.corrcoef(rankdata(cp),rankdata(reg))[0,1],d['correlation']['spearman'])
            ids=[i for i,k in enumerate(d['dec']) if k!='common_optimum']
            assert close(np.corrcoef(np.asarray(cp)[ids],np.asarray(reg)[ids])[0,1],d['correlation_without_common']['pearson'])
            assert close(np.corrcoef(rankdata(np.asarray(cp)[ids]),rankdata(np.asarray(reg)[ids]))[0,1],d['correlation_without_common']['spearman'])
            for k,z in defs.items():
                if z['config']['mode']=='offset':
                    mu=np.asarray(z['means']);assert z['m_card']==1 and all(len(set(mu[:,i]))==len(mu) for i in range(len(mu)))
                    assert np.allclose(np.diff(np.sort(mu)[:,-2:],axis=1),z['optimal_gap'])
            for gap,methods in d['offset_slopes'].items():
                for m,v in methods.items():
                    As=[4,8,16,32];values=[groups[f'D/offset/{a}/{gap}'][m]['regret'] for a in As]
                    assert close(np.polyfit(np.log(As),np.log(values),1)[0],v)
    return dict(mode=prefix,heldout_rows=count,validation_scores=val_count,completed_vote_cells=votes,
                reference_glr_resets=check_glr(ROOT/('.smoke' if prefix=='smoke' else '.full')))


if __name__=='__main__':
    print(json.dumps([audit(v) for v in ['smoke','results']],indent=2))

