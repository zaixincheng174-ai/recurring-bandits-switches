"""Tier 1 CPU verification. NumPy batches independent streams. Exact KL indices use a native hot loop."""
import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import platform
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import gammaln,logsumexp,xlogy
from scipy.stats import pearsonr,spearmanr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tabular_core as old
import theory_stress_core as stress

SEEDS=(11,22,33,44,55)
VALID=(711,722,733)
SINGLE='Tuned-single-mTS';TWO='Two-rate-mTS';LITE='VMAT-Lite';IMM='ESMS-Imm'
GLR='GLR-klUCB';ALL='All-FS';KNOWN='Known-2-FS';PM='Known-prototype-mTS'
GAMMAS=('0.25M','M','sqrt(ML)','L','2L')

def save(path,obj):
    old.write(path,obj)

def parameters(T,A,M,L,lite=False):
    K=L+1;m=min(M,K);lam=100*math.log(2*A*T);E=m*(A-1).bit_length()
    cap=min(A,1+E*math.ceil(10*m*(1+lam)+10*lam))
    d=math.ceil(12*lam);d+=int(d%2==0);D=T.bit_length()
    B=T/(m**3*(A+K));bmin=1<<math.ceil(math.log2(160000*(cap+1)*lam))
    scales=[1<<i for i in range(D) if bmin<=1<<i<=B]
    if lite:
        scales=[8,32,128];D=4;d=3;cap=min(A,1+2*E)
    sc={}
    for j,b in enumerate(scales):
        pp=math.sqrt(m**3*A*b/T)
        if lite:
            pp=min(.8,2*pp);eps=.12/math.sqrt(b);F=.25+.5*pp*L/A;J=max(2,math.ceil(2*F))
            loose=F;eta=math.sqrt(2*math.log(A+1)/b);slot=j
        else:
            eps=100*math.sqrt((cap+1)*lam/b);F=lam+2*pp*L/A;J=math.ceil(64*m*F)
            loose=4*F;eta=math.sqrt(lam/((cap+1)*b));slot=b.bit_length()-1
        sc[slot]=dict(b=b,p=pp,eps=eps,F=F,J=J,loose_threshold=loose,eta=eta)
    return dict(T=T,A=A,M=M,L=L,K=K,m=m,lam=lam,E=E,s=cap,D=D,B=B,d=d,bmin=bmin,sc=sc,
                share=(L/max(T-1,1) if lite else 1/(T+1)),
                eta0=(math.sqrt(2*max(1,L)*math.log(max(T,2))/(2*T)) if lite else math.sqrt((K+E+1)*lam/((cap+1)*T))),
                lite=lite)

def location(P,t):
    """Zero-based coordinates. k counts only this cell's owned scale slots."""
    frame,slot=divmod(t,P['D']);F=P['T']//P['D']
    if frame>=F:return ('tail',frame,slot,None,None)
    s=P['sc'].get(slot)
    if s is None:return ('base',frame,slot,None,None)
    length=2*P['d']*s['b'];c,k=divmod(frame,length)
    if c>=F//length:return ('base',frame,slot,None,None)
    return ('cell',frame,slot,c,k)


class IndexedTape:
    """A precommitted counter-indexed pseudorandom tape for impractically large calendars."""
    def __init__(self,seed,tag,kind='uniform',parameter=0):
        self.seed=seed;self.tag=tag;self.kind=kind;self.parameter=parameter;self.block=None
    def __getitem__(self,i):
        block,offset=divmod(i,1024)
        if block!=self.block:
            rng=np.random.Generator(np.random.Philox(np.random.SeedSequence([self.seed,self.tag,block])))
            if self.kind=='integer':self.values=rng.integers(self.parameter,size=1024)
            else:
                self.values=rng.random(1024)
                if self.kind=='mark':self.values=self.values<self.parameter
            self.block=block
        return self.values[offset]


class Coins:
    def __init__(self,P,seed):
        # Separate streams; indices depend only on (calendar slot, cell, round, update).
        T=P['T'];A=P['A'];self.marks={};self.cands={}
        rng=lambda tag:np.random.default_rng([seed,tag])
        for slot,sc in P['sc'].items():
            n=T//(2*P['d']*sc['b']*P['D'])
            self.marks[slot]=(rng(100+2*slot).random(n)<sc['p'] if n<=10**6 else IndexedTape(seed,100+2*slot,'mark',sc['p']))
            self.cands[slot]=(rng(101+2*slot).integers(A,size=n) if n<=10**6 else IndexedTape(seed,101+2*slot,'integer',A))
        self.base=rng(1).random(T) if T<=10**6 else IndexedTape(seed,1)
        self.trial=rng(2).random(T) if T<=10**6 else IndexedTape(seed,2)
        self.admit=rng(3).random((P['E']+1,A))


class FS:
    def __init__(self,arms,eta,share):
        self.arms=tuple(arms);self.k=len(arms);self.p=[1/self.k]*self.k;self.eta=eta;self.share=share
    def draw(self,u):
        if self.k==1:self.i=0
        else:
            v=0.;self.i=self.k-1
            for i,p in enumerate(self.p):
                v+=p
                if u<v:self.i=i;break
        return self.arms[self.i]
    def feedback(self,loss):
        if self.k==1:return
        p=self.p;i=self.i;v=p[i];w=v*math.exp(-self.eta*loss/v);z=sum(p)-v+w
        p[i]=w;mix=self.share/self.k;stay=(1-self.share)/max(z,1e-300)
        self.p=[stay*x+mix for x in p]


class VMAT:
    def __init__(self,P,coins):
        self.P=P;self.coins=coins;self.S=[0];self.weights=np.full(P['A'],1/P['A']);self.u=0
        self.base=FS(self.S,P['eta0'],P['share']);self.fallback=False;self.status={};self.trials={}
        self.loose={i:np.zeros(P['A'],int) for i in P['sc']};self.strict={i:np.zeros(P['A'],int) for i in P['sc']}
        self.lifetime={'loose':0,'strict':0};self.events=[];self.updates=[];self.aborts=0;self.cells=[]
    def act(self,t):
        P=self.P;kind,frame,slot,c,k=location(P,t);self.where=(kind,slot,c,k)
        if self.fallback or kind=='tail':self.route='fixed';return 0
        if kind=='cell':
            sc=P['sc'][slot];b=sc['b']
            if k==0:
                a=int(self.coins.cands[slot][c]);self.status[slot]=('active' if self.coins.marks[slot][c] and a not in self.S else 'passive',c,a)
                self.trials[slot]=dict(yes=[0,0],pulls=0,counts=[])
            status,_,a=self.status[slot]
            if status=='active':
                trial=self.trials[slot];self.route='trial'
                if k%b==0:
                    trial['fs']=FS([*self.S,a],sc['eta'],P['share']);trial['pulls']=0
                self.arm=trial['fs'].draw(self.coins.trial[t]);return self.arm
        self.route='base';return self.base.draw(self.coins.base[t])
    def observe(self,t,y):
        if self.route=='fixed':return
        if self.route=='base':self.base.feedback((1-y)/2);return
        _,slot,c,k=self.where;P=self.P;sc=P['sc'][slot];b=sc['b'];d=P['d']
        a=self.status[slot][2];trial=self.trials[slot];phase=int(k>=d*b)
        is_a=self.arm==a;trial['fs'].feedback((1-y+(2+2*phase)*sc['eps']*is_a)/2)
        trial['pulls']+=is_a
        if (k+1)%b==0:
            trial['yes'][phase]+=trial['pulls']>b/2;trial['counts'].append(int(trial['pulls']))
        if k+1==2*d*b:
            lo,hi=[int(v>d//2) for v in trial['yes']]
            self.cells.append([t,slot,a,*trial['counts']])
            self.loose[slot][a]+=lo;self.strict[slot][a]+=hi
            self.lifetime['loose']+=lo;self.lifetime['strict']+=hi
            self.status[slot]=('complete',c,a)
            if self.strict[slot][a]>=sc['J']:self.update(t,slot)
    def update(self,t,slot):
        P=self.P
        if self.u==P['E']:
            self.fallback=True;self.updates.append(dict(after=t,reason='epoch_cap'));return
        H=np.flatnonzero(self.loose[slot]>=P['sc'][slot]['loose_threshold'])
        self.weights[H]*=2
        take=H[self.coins.admit[self.u,H]<np.minimum(1,self.weights[H])]
        self.S=sorted(set(self.S).union(take.tolist()))
        if len(take):self.events.append((t+1,take.tolist()))
        self.u+=1;self.fallback=len(self.S)>P['s']
        self.updates.append(dict(after=t,H=H.tolist(),admitted=take.tolist(),fallback=self.fallback))
        for j,(status,c,a) in list(self.status.items()):
            if status=='active':
                self.status[j]=('aborted',c,a);self.trials.pop(j,None);self.aborts+=1
        for counter in [*self.loose.values(),*self.strict.values()]:counter.fill(0)
        self.base=FS(self.S,P['eta0'],P['share'])


def exact_audit():
    checks={}
    P=parameters(25,4,2,2);P.update(D=3,d=1,s=4,E=4)
    def sc(b):return dict(b=b,p=1,eps=.01,F=.25,J=1,loose_threshold=1,eta=.01)
    P['sc']={0:sc(1),1:sc(2)}
    coins=Coins(P,88);coins.marks[0][0]=False
    coins.cands[0][:]=1;coins.cands[1][:]=2;coins.trial[:]=.999;coins.admit[:]=.35
    assert location(P,0)==('cell',0,0,0,0) and location(P,10)==('cell',3,1,0,3)
    assert location(P,24)[0]=='tail'
    rest=dict(P,T=22);assert location(rest,19)[0]=='base' and location(rest,21)[0]=='tail'
    checks['calendar_and_leftovers']=True
    def fixture(params):
        v=VMAT(params,coins);trace=[]
        for t in range(params['T']):
            a=v.act(t);route=v.route;v.observe(t,1);trace.append((t,a,route,list(v.S)))
            if t==9 and params['E']>0:assert all(x.sum()==0 for x in [*v.loose.values(),*v.strict.values()])
        return v,trace
    v,tr=fixture(P)
    assert tr[9][2]=='trial' and tr[9][3]==[0,1] and tr[10][2]=='base' and v.aborts>=1
    assert tr[13][2]=='trial' and tr[24][1:3]==(0,'fixed')
    checks.update(slot_order_flag1=True,immediate_abort_and_epoch_reset=True,reactivation_at_grid_start=True,final_incomplete_frame=True)
    assert v.updates[0]['H']==[1] and v.updates[0]['admitted']==[1]
    checks['admission_uses_doubled_weight']=True
    cap,ct=fixture(dict(P,s=1));assert cap.fallback and all(z[2]=='fixed' for z in ct[10:])
    ep,et=fixture(dict(P,E=0));assert ep.fallback and all(z[2]=='fixed' for z in et[10:])
    checks.update(active_cap_fallback=True,update_cap_fallback=True)
    q=Coins(P,77);q2=Coins(P,77)
    for t in range(25):
        if t==0:v=VMAT(P,q)
        v.observe(t, int(v.act(t)==0))
    assert np.array_equal(q.admit,q2.admit) and np.array_equal(q.trial,q2.trial) and np.array_equal(q.base,q2.base)
    assert all(np.array_equal(q.marks[k],q2.marks[k]) and np.array_equal(q.cands[k],q2.cands[k]) for k in P['sc'])
    checks['independent_predrawn_tapes']=True
    a=FS([0,1],.2,.1);a.draw(.51);a.feedback(.4)
    norm=1+math.exp(-.2*.4/.5);assert abs(a.p[0]-(.9/norm+.05))<1e-14
    checks['exact_fixed_share_loss_update']=True
    mtest=dict(P,T=12,D=1,d=3,sc={0:sc(2)})
    ctape=Coins(mtest,76);ctape.cands[0][:]=1
    ctape.trial[:]=[.999,0,.999,.999,.999,.999,.999,.999,.999,0,0,0]
    vt=VMAT(mtest,ctape)
    for t in range(12):vt.observe(t,int(vt.act(t)==1))
    assert vt.lifetime=={'loose':1,'strict':0} and not vt.updates
    checks['strict_majority_within_and_across_trials']=True
    huge=parameters(10**24,16,2,50);ht=Coins(huge,79);v=VMAT(huge,ht)
    assert huge['sc'] and any(huge['T']//(2*huge['d']*x['b']*huge['D'])>0 for x in huge['sc'].values())
    last=ht.base[10**20];_=ht.base[1];assert ht.base[10**20]==last
    for t in range(huge['D']):v.observe(t,int(v.act(t)==0))
    assert {k:val[1] for k,val in v.status.items()}=={k:0 for k,x in huge['sc'].items() if huge['T']//(2*huge['d']*x['b']*huge['D'])>0}
    checks['nonempty_exact_calendar_and_order_independent_lazy_coins']=True
    ep=parameters(100000,100,5,200);v=VMAT(ep,Coins(ep,55))
    for t in range(ep['T']):assert v.act(t)==0;v.observe(t,t%2)
    checks['exact_finite_path_all_singleton_base']=True
    rows=[]
    for A,M,L in [(100,5,200),(16,2,50)]:
        for T in (10**5,10**6,10**8,10**10,10**12):
            q=parameters(T,A,M,L);b=q['bmin'];span=2*q['d']*b*q['D']
            pb=math.sqrt(q['m']**3*A*b/T);F=q['lam']+2*pb*L/A;J=math.ceil(64*q['m']*F)
            rows.append(dict(**q,radius_min_dyadic=b,eligible_dyadics=[s['b'] for s in q['sc'].values()],
                formal_p_at_radius_min=pb,formal_J_at_radius_min=J,min_cell_rounds=span,
                formal_trigger_rounds=span*J,formal_trigger_over_T=span*J/T,
                complete_cells_at_radius_min=T//span,eligible_trigger_possible=any(T//(2*q['d']*s['b']*q['D'])>=s['J'] for s in q['sc'].values())))
    return dict(checks=checks,feasibility=rows,fixture_trace=tr,fixture_updates=v_updates(P,coins))


def v_updates(P,coins):
    v=VMAT(P,coins)
    for t in range(P['T']):a=v.act(t);v.observe(t,1)
    return v.updates


# Native index/hull loop: NumPy supplies the Bernoulli tapes and evaluates regret.
# Only the selected arm's outcome is read on a round.
KL_KERNEL=r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
struct Pt { int n,s; };
static long long cross(Pt a,Pt b,Pt c){
 return (long long)(b.n-a.n)*(c.s-a.s)-(long long)(b.s-a.s)*(c.n-a.n);
}
static void push(std::vector<Pt>& h,Pt v,int side){
 while(h.size()>=2 && side*cross(h[h.size()-2],h.back(),v)<=0) h.pop_back();
 h.push_back(v);
}
static double upper(int n,int s,double entropy,double f){
 if(!n||s==n)return 1.;
 if(!s)return -std::expm1(-f/n);
 double p=(double)s/n, lo=p, hi=1.;
 double q=std::min(.9999999999999999,p+std::sqrt(2*p*(1-p)*f/n)+f/n);
 for(int j=0;j<70;j++){
  double v=entropy-s*std::log(q)-(n-s)*std::log1p(-q)-f;
  if(std::abs(v)<1e-11)return q;
  if(v>0)hi=q;else lo=q;
  if(hi-lo<2e-14)return (lo+hi)/2;
  double step=q-v*q*(1-q)/(n*(q-p));
  q=(step>lo && step<hi)?step:(lo+hi)/2;
 }
 return (lo+hi)/2;
}
extern "C" double inv_kl(int n,int s,double f){
 if(!s||s==n||!n)return upper(n,s,0.,f);
 return upper(n,s,s*std::log((double)s/n)+(n-s)*std::log1p(-(double)s/n),f);
}
extern "C" int run_glr(int T,int A,int L,const unsigned char* rew,const int* perm,unsigned char* acts){
 std::vector<int> n(A),s(A);std::vector<double> ent(A),h(T+1);
 for(int j=1;j<=T;j++)h[j]=j*std::log(j);
 std::vector<std::vector<Pt>> low(A),high(A);
 int age=0,rest=0,champ=perm[0];
 int period=(int)std::ceil(A/std::min(.5,std::sqrt((double)A*L/T)));
 for(int t=0;t<T;t++){
  int a=champ,z=age%period;
  if(z<A)a=perm[z];
  else{
   double g=std::log((double)std::max(2,age)),f=g+3*std::log(std::max(1.,g));
   double q=upper(n[a],s[a],ent[a],f),lq=0.,l1=0.;
   if(q<1.){lq=std::log(q);l1=std::log1p(-q);}
   for(int k=0;k<A && q<1.;k++){
    int j=perm[k];if(j==a)continue;
    if(!n[j] || s[j]>=n[j]*q || ent[j]-s[j]*lq-(n[j]-s[j])*l1<f-1e-12){
      double alt=upper(n[j],s[j],ent[j],f);
      if(alt>q){q=alt;a=j;if(q<1.){lq=std::log(q);l1=std::log1p(-q);}}
    }
   }
   champ=a;
  }
  acts[t]=(unsigned char)a;
  if(n[a]){Pt v{n[a],s[a]};push(low[a],v,1);push(high[a],v,-1);}
  int m=++n[a],v=(s[a]+=rew[(size_t)t*A+a]);age++;
  ent[a]=h[v]+h[m-v]-h[m];double maxg=0.;
  for(const auto* hull:{&low[a],&high[a]})for(Pt p:*hull){
   int u=v-p.s,k=m-p.n;
   maxg=std::max(maxg,h[p.s]+h[p.n-p.s]-h[p.n]+h[u]+h[k-u]-h[k]-ent[a]);
  }
  if(maxg>std::log1p(std::pow(m,1.5)/.05)){
   age=0;rest++;champ=perm[0];
   for(int j=0;j<A;j++){n[j]=s[j]=0;ent[j]=0.;low[j].clear();high[j].clear();}
  }
 }
 return rest;
}
"""

def build_kernel(root):
    so=root/'kl_index_kernel.so'
    subprocess.run(['clang++','-O3','-std=c++17','-shared','-fPIC','-x','c++','-','-o',str(so)],
                   input=KL_KERNEL,text=True,check=True)
    lib=ctypes.CDLL(str(so));lib.inv_kl.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double];lib.inv_kl.restype=ctypes.c_double
    lib.run_glr.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*3
    return lib


def apport(T,k):return stress.apportion(T,np.ones(k))
def durations(T,K,mode,seed):
    if mode=='balanced':return apport(T,K)
    if mode=='dyadic':return stress.apportion(T,np.exp2(np.random.default_rng([seed,147,K]).permutation(np.arange(K)%14)))
    return np.r_[int(.7*T),int(.1*T),apport(T-int(.7*T)-int(.1*T),K-2)]


def compromise(A,T,L,seed,literal):
    rng=np.random.default_rng([seed,A,461]);x=np.linspace(0,1,A)
    mu=np.stack([.5-.25*x*x,.5+.25*(2*x-x*x)])
    interior=rng.permutation(x[1:-1]);h=T//2;first=np.empty(h,np.uint8)
    phases=apport(h,len(interior));quotas=apport(L//2,len(interior)) if L//2>=len(interior) else np.bincount(np.arange(L//2),minlength=len(interior))
    pos=0;last=0;draws=0;forced=0
    for p,size,target in zip(interior,phases,quotas):
        vals=(rng.random(size)<p).astype(np.uint8)
        if literal:first[pos:pos+size]=vals
        else:
            for j in range(size):
                if pos+j==0:
                    first[0]=last;continue
                if target:
                    draw=int(vals[j]);draws+=1
                    if size-j==target and draw==last:draw=1-last;forced+=1
                    target-=int(draw!=last);last=draw
                first[pos+j]=last
            assert target==0
        pos+=size
    n=L//2
    second=np.repeat((1-int(first[-1])+np.arange(n))%2,apport(T-h,n))
    path=np.r_[first,second].astype(np.uint8)
    return mu,path,dict(phase_p=interior.tolist(),phase_durations=phases.tolist(),
        first_switches=int(np.count_nonzero(np.diff(first))),second_switches_including_boundary=n,
        iid_draws_before_quota=draws if not literal else h,forced_boundary_draws=forced)


def libraries():
    a=np.arange(16);r=np.arange(4)[:,None]
    lib={}
    lib['common_optimum']=.35+.09*np.sin(.7*a+r)+.40*(a==0)
    lib['weak_disjoint']=.5+.055*(a==r)
    lib['strong_disjoint']=.38+.40*(a==r)
    lib['two_optima']=.45+.14*(a==(r//2))+.026*np.cos(a+r)
    lib['overlapping_peaks']=.36+.26*np.exp(-((a-2*r-3)/3.)**2)
    lib['compromise']=.32+.32*(a==r)+.27*(a==6)
    lib['informative_sensors']=.38+.19*(a==r)+.15*((a>=8)&((a+r)%4==0))-.19*((a>=8)&((a+r)%4!=0))
    lib['asymmetric']=.33+.055*np.sin(a*.7+r*.9)+(.12+.055*r)*(a==r+2)
    return lib


def make_cases(smoke):
    T=2400 if smoke else 100000;Tb=4000 if smoke else 200000
    cases={}
    for A in (16,64):
        for mode in ('exact-L','iid-mixture'):
            cases[f'B/{A}/{mode}']=dict(block='B',A=A,K=401 if not smoke else 41,T=Tb,mode=mode)
    for A,K in [(8,101),(32,101),(128,101),(64,17),(64,65),(64,257)]:
        for gap in ('fixed','shrinking'):
            for mode in ('balanced','dyadic','late'):
                cases[f'C/{A}/{K}/{gap}/{mode}']=dict(block='C',A=A,K=K,T=T,mode=mode,gap=gap)
    for A in (4,8,16,32):
        for gap in ('fixed','shrinking'):
            cases[f'D/offset/{A}/{gap}']=dict(block='D',A=A,K=129,T=(2580 if smoke else 64500),mode='offset',gap=gap)
    for name,mu in libraries().items():
        cases[f'D/dec/{name}']=dict(block='D',A=16,K=129,T=(2580 if smoke else 64500),mode='dec',library=name)
    return cases


def instance(c,seed):
    A,K,T=c['A'],c['K'],c['T'];L=K-1;mode=c['mode']
    if c['block']=='B':return compromise(A,T,L,seed,mode=='iid-mixture')
    if c['block']=='C':
        delta=min(.4,2*math.sqrt(K/T));mu=np.full((2,A),.45)
        if c['gap']=='fixed':mu[:,0]=.6;mu[1,1]=.8
        else:mu[:]=.5-delta;mu[:,0]=.5;mu[1,1]=.5+delta
        path=np.repeat(np.arange(K)%2,durations(T,K,mode,seed)).astype(np.uint8)
        return mu,path,{}
    if mode=='offset':
        M=A;h=T//K;delta=.25 if c['gap']=='fixed' else min(.4,.5*math.sqrt((M-1)/h))
        mu=.5+1e-5*np.arange(1,M+1)[:,None]+delta*np.eye(M)
    else:mu=libraries()[c['library']];M=4
    rng=np.random.default_rng([seed,981,M]);seq=[int(rng.integers(M))]
    for j in range(1,K):
        z=int(rng.integers(M-1));seq.append(z+int(z>=seq[-1]))
    return mu,np.repeat(seq,T//K).astype(np.uint8),{}


def groupkey(c):return c['block'],c['A'],c['K'],c['T'],('dec' if c['mode']=='dec' else '')
def gamma(key,M,L,T):return {'0.25M':.25*M,'M':M,'sqrt(ML)':math.sqrt(M*L),'L':L,'2L':2*L}[key]/T


class Env:
    def __init__(self,keys,seeds,rates=None):
        self.keys=keys;self.seeds=seeds;self.n=len(keys);self.row=np.arange(self.n)
        c=CASES[keys[0]];self.A=c['A'];self.T=c['T'];self.L=np.full(self.n,c['K']-1)
        self.mus=np.stack([TABLE[k] for k in keys]);self.states=np.stack([PATHS[k,s] for k,s in zip(keys,seeds)],axis=1)
        self.tape=COINS[c['block']];self.si=np.array([SINDEX[s] for s in seeds])
        self.actions=np.empty((self.T,self.n),np.uint8);self.round=0
    def pull(self,t,a):
        self.actions[t]=a
        self.round=t+1
        return (self.tape[self.si,t,a]<self.mus[self.row,self.states[t],a]).astype(np.int32)


def kl_glr(env):
    details=[]
    for i,(key,seed) in enumerate(zip(env.keys,env.seeds)):
        A,T=env.A,env.T;mu=TABLE[key];path=PATHS[key,seed];coins=env.tape[SINDEX[seed],:T,:A]
        reward=np.empty((T,A),np.uint8)
        for lo in range(0,T,4096):
            sl=slice(lo,min(T,lo+4096));reward[sl]=coins[sl]<mu[path[sl]]
        perm=np.random.default_rng([seed,391]).permutation(A).astype(np.int32)
        action=np.empty(T,np.uint8)
        n=LIB.run_glr(T,A,int(env.L[i]),reward.ctypes.data,perm.ctypes.data,action.ctypes.data)
        env.actions[:,i]=action;details.append(dict(global_resets=n))
    env.round=env.T;return details


def vmat_run(env,lite=True):
    result=[]
    for i,(key,seed) in enumerate(zip(env.keys,env.seeds)):
        A,T,L=env.A,env.T,int(env.L[i]);P=parameters(T,A,2,L,lite);v=VMAT(P,Coins(P,seed+300))
        mu=TABLE[key];path=PATHS[key,seed];coins=env.tape[SINDEX[seed]]
        for t in range(T):
            arm=v.act(t);env.actions[t,i]=arm
            v.observe(t,int(coins[t,arm]<mu[path[t],arm]))
        result.append(dict(initial=[0],admissions=v.events,updates=v.updates,loose=v.lifetime['loose'],
                     strict=v.lifetime['strict'],completed_cell_pull_counts=v.cells,final_S=v.S,aborted=v.aborts,fallback=v.fallback))
    env.round=env.T;return result


def immediate(env):
    N,A,T=env.n,env.A,env.T;i=env.row;rng=np.random.default_rng([731,A]);active=np.zeros((N,A),bool);active[:,0]=True
    p=active.astype(float);cand=np.full(N,-1,int);ref=np.zeros(N,int);step=np.zeros(N,int);cap=np.zeros(N,int)
    score=np.zeros(N);events=[[] for _ in i];probes=np.zeros(N,int);scales=2**np.arange(3,11)
    prob=np.minimum(1/(2*math.log2(T)),np.sqrt(2*A/(scales*T)))
    cdf=np.cumsum(prob*np.r_[np.cumprod(1-prob[::-1])[::-1][1:],1])
    share,eta=stress.fs_rates(active.sum(1),env.L,T)
    for t in range(T):
        b=np.searchsorted(cdf,rng.random(N));hh=np.flatnonzero((cand<0)&(active.sum(1)<A)&(b<len(scales)))
        if len(hh):
            cand[hh]=np.where(~active[hh],rng.random((len(hh),A)),-1).argmax(1)
            ref[hh]=np.minimum((np.cumsum(p[hh],1)<rng.random(len(hh))[:,None]).sum(1),A-1)
            step[hh]=0;score[hh]=0;cap[hh]=2*scales[b[hh]]
        testing=cand>=0;chall=testing&(step%2==0);a=stress.sampling(p,rng.random(N))
        a=np.where(testing,np.where(chall,cand,ref),a);y=env.pull(t,a)
        stress.fs_update(p,a,y,active,share,eta,~testing)
        score+=np.where(testing,np.where(chall,y,-y),0);step+=testing;probes+=testing
        check=testing&(step%2==0)&(step>=16);margin=np.sqrt(np.maximum(step,1)*math.log(20)/4)
        accept=check&(score>margin);reject=check&(score< -margin)
        for h in np.flatnonzero(accept):
            arm=int(cand[h]);active[h,arm]=True;p[h]=active[h]/active[h].sum()
            events[h].append((t+1,[arm]))
        if accept.any():share,eta=stress.fs_rates(active.sum(1),env.L,T)
        cand[accept|reject|(testing&(step>=cap))]=-1
    return [dict(initial=[0],admissions=z,final_S=np.flatnonzero(active[h]).tolist(),
            loose=None,strict=None,probe_rounds=int(probes[h])) for h,z in enumerate(events)]


def encode_path(path):
    indices=np.r_[0,np.flatnonzero(np.diff(path))+1];length=np.diff(np.r_[indices,len(path)])
    if len(indices)>1500:
        assert path.max()<=1
        return dict(encoding='bits-little',T=len(path),data=np.packbits(path,bitorder='little').tobytes().hex())
    return dict(encoding='rle',states=path[indices].tolist(),lengths=length.tolist())


def assess(env,h,details,method):
    key=env.keys[h];seed=env.seeds[h];cfg=CASES[key];mu=TABLE[key];A,T=env.A,env.T
    r=PATHS[key,seed];act=env.actions[:,h];best=mu.max(1);optimal=mu.argmax(1)
    v=best[r]-mu[r,act];indices=np.arange(T)
    if 'initial' in details:S=details['initial'].copy()
    elif method==KNOWN:S=np.unique(optimal).tolist()
    else:S=list(range(A))
    initial=S.copy();timeline=[];mbr=0.;mbrlate=0.;lo=0
    for at,added in [*details.get('admissions',[]),(T,[])]:
        sub=r[lo:at];counts=np.bincount(sub,minlength=len(mu))
        diff=best-mu[:,S].max(1);mbr+=counts@diff
        if at>T//2:mbrlate+=np.bincount(r[max(lo,T//2):at],minlength=len(mu))@diff
        timeline.append(dict(start=lo,end=at,size=len(S),visits=counts.tolist()))
        S=sorted(set(S).union(added));lo=at
    # Unrestricted methods can play every arm; their missing term is identically zero.
    counts=np.bincount(r.astype(np.int64)*A+act,minlength=len(mu)*A).reshape(-1,A)
    late=np.bincount(r[T//2:].astype(np.int64)*A+act[T//2:],minlength=len(mu)*A).reshape(-1,A)
    total=float(v.sum());post=float(v[T//2:].sum())
    assert abs(total-(counts*(best[:,None]-mu)).sum())<1e-6
    out=dict(case=key,seed=seed,method=method,regret=total,missing=float(mbr),tracking=total-mbr,
             post_window=post,post_missing=float(mbrlate),post_tracking=post-mbrlate,
             pull_counts=counts.tolist(),post_pulls=late.tolist(),initial_S=initial,final_S=S,
             peak_size=max(len(S),max(z['size'] for z in timeline)),S_intervals=timeline,details=details)
    if cfg['mode']=='late':
        onset=int(.7*T);dur=int(.1*T);secret=act[onset:onset+dur]==1
        pref=np.r_[0,np.cumsum(secret)];hit=np.flatnonzero(pref[20:]-pref[:-20]>=16)
        delay=int(hit[0]+19) if len(hit) else None
        postc=np.bincount(r[onset:].astype(int)*A+act[onset:],minlength=len(mu)*A).reshape(-1,A)
        out['late_arrival']=dict(delay=delay,censored=delay is None,restricted=dur if delay is None else delay,
            post_arrival_regret=float(v[onset:].sum()),post_arrival_pulls=postc.tolist(),
            first_excursion_regret=float(v[onset:onset+dur].sum()),first_excursion_pulls=np.bincount(act[onset:onset+dur],minlength=A).tolist(),onset=onset,duration=dur,
            excursion_arm1_bits=np.packbits(secret,bitorder='little').tobytes().hex())
    return out


def execute(job):
    keys,method=job;timer=time.monotonic()
    if method=='tune':
        task_keys=[];ss=[];hs=[]
        for key in keys:
            for choice in GAMMAS:
                for seed in VAL:task_keys.append(key);ss.append(seed);hs.append(choice)
        env=Env(task_keys,ss);T=env.T;M=len(TABLE[keys[0]])
        env.L=np.array([gamma(j,M,CASES[k]['K']-1,T)*T for j,k in zip(hs,task_keys)])
        stress.mts(env,M,False,False)
        grid={key:{j:[] for j in GAMMAS} for key in keys}
        valcounts={key:{j:[] for j in GAMMAS} for key in keys}
        for i,(key,seed,j) in enumerate(zip(task_keys,ss,hs)):
            mu=TABLE[key];r=PATHS[key,seed];a=env.actions[:,i]
            grid[key][j].append(float((mu.max(1)[r]-mu[r,a]).sum()))
            valcounts[key][j].append(np.bincount(r.astype(int)*env.A+a,minlength=mu.size).reshape(mu.shape).tolist())
        record={k:dict(scores=v,state_pulls=valcounts[k],selected=min(GAMMAS,key=lambda j:st.mean(v[j]))) for k,v in grid.items()}
        return record,dict(batch=keys[0],method=method,n=env.n,seconds=time.monotonic()-timer)
    cases=[k for k in keys for _ in TEST];ss=list(TEST)*len(keys);env=Env(cases,ss)
    M=len(TABLE[keys[0]])
    if method in (SINGLE,TWO):
        if method==SINGLE:
            env.L=np.array([gamma(LOCK[k]['selected'],M,CASES[k]['K']-1,env.T)*env.T for k in cases])
        ds=stress.mts(env,M,method==TWO,False)
        ds=[{k:v for k,v in z.items() if k in ('final_library','promotions','evictions','recurrence_hazard','novelty_hazard')} for z in ds]
    elif method==LITE:ds=vmat_run(env)
    elif method==IMM:ds=immediate(env)
    elif method==GLR:ds=kl_glr(env)
    elif method=='SW-UCB':ds=old.sw(env)
    elif method=='MASTER-UCB':ds=old.master(env)
    elif method in (ALL,KNOWN):
        choices=list(range(env.A)) if method==ALL else np.unique(TABLE[keys[0]].argmax(1)).tolist()
        ds=stress.fixedshare(env,choices)
    elif method==PM:
        rng=np.random.default_rng([8791,env.A]);p=np.full((env.n,M),1/M);h=env.L/env.T
        optimal=env.mus.argmax(2);ii=env.row
        for t in range(env.T):
            if t:p=(1-h[:,None])*p+h[:,None]*(1-p)/(M-1)
            j=stress.sampling(p,rng.random(env.n));a=optimal[ii,j];y=env.pull(t,a)
            lk=env.mus[ii,:,a];p*=np.where(y[:,None],lk,1-lk);p/=p.sum(1,keepdims=True)
        ds=[dict(known_means=True,hidden_boundaries=True)]*env.n
    else:raise ValueError(method)
    assert env.round==env.T
    return [assess(env,h,z,method) for h,z in enumerate(ds)],dict(batch=keys[0],method=method,n=env.n,seconds=time.monotonic()-timer)


def dec_lp(mu,u,lam):
    mix=u@mu;kl=xlogy(mu,mu/mix)+xlogy(1-mu,(1-mu)/(1-mix))
    cost=mu.max(1)[:,None]-mu-lam*kl
    mask=u>0;C=cost[mask];A=mu.shape[1]
    res=linprog(np.r_[np.zeros(A),1.],A_ub=np.c_[C,-np.ones(len(C))],b_ub=np.zeros(len(C)),
        A_eq=np.r_[np.ones(A),0.][None,:],b_eq=[1.],bounds=[(0,None)]*A+[(None,None)],method='highs')
    if not res.success:raise RuntimeError(res.message)
    p=res.x[:-1];value=res.fun
    dual=-res.ineqlin.marginals
    residual=float(max(abs(p.sum()-1),abs(dual.sum()-1),abs(max(C@p)-min(dual@C))))
    return float(value),p.tolist(),residual


def dec_job(arg):
    name,smoke=arg;mu=libraries()[name]
    # Interior approximations of simplex faces keep all supported alternatives.
    N=4 if smoke else 8
    lattice=[np.array([i,j,k,N-i-j-k])/N for i in range(N+1) for j in range(N-i+1) for k in range(N-i-j+1)]
    ls=(.5,2,8) if smoke else (.125,.25,.5,1.,2.,4.,8.,16.,32.,64.,128.,256.)
    curve=[]
    for lam in ls:
        best=-np.inf;u0=None;worstgap=0.;nsol=0;seen={}
        def value(u):
            nonlocal worstgap,nsol
            u=(1-1e-7)*u+1e-7/4;key=tuple(u.round(12))
            if key not in seen:
                seen[key]=dec_lp(mu,u,lam);nsol+=1;worstgap=max(worstgap,seen[key][2])
            return seen[key]
        vals=[value(u)[0] for u in lattice];idx=int(np.argmax(vals));u0=lattice[idx].copy();coarse=vals[idx]
        for step in [1/(2*N),1/(4*N),1/(8*N),1/(16*N)]:
            for _ in range(4):
                proposals=[u0]
                for i in range(4):
                    if u0[i]+1e-12<step:continue
                    for j in range(4):
                        if i!=j:
                            v=u0.copy();v[i]-=step;v[j]+=step;proposals.append(v)
                scores=[value(v)[0] for v in proposals];idx=int(np.argmax(scores))
                if idx==0:break
                u0=proposals[idx]
        val,p,_=value(u0)
        # A point-mass prior yields exactly zero on its actual support.
        if val<0:val=0.;u0=np.eye(4)[0];p=np.eye(mu.shape[1])[int(mu[0].argmax())].tolist();used=u0
        else:used=(1-1e-7)*u0+1e-7/4
        curve.append(dict(lambda_=lam,D_estimate=val,prior=used.tolist(),action_mix=p,grid_D=max(0.,coarse),
                          lp_calls=nsol,max_inner_duality_residual=worstgap))
    row=max(curve,key=lambda v:v['lambda_']*v['D_estimate'])
    return name,dict(curve=curve,d0_estimate=row['lambda_']*row['D_estimate'],lambda_at_max=row['lambda_'])


def summaries(rows,cases):
    groups={}
    for k,c in cases.items():
        rr=[v for v in rows if v['case']==k];g={}
        for method in sorted(set(v['method'] for v in rr)):
            vs=[v for v in rr if v['method']==method]
            z={f:st.mean(v[f] for v in vs) for f in ['regret','missing','tracking','post_window','post_missing','post_tracking','peak_size']}
            z['final_size']=st.mean(len(v['final_S']) for v in vs)
            if method in (IMM,LITE):
                z.update(admitted=st.mean(sum(len(a) for _,a in v['details']['admissions']) for v in vs))
                for which in ('loose','strict'):
                    z[which]=st.mean(v['details'][which] for v in vs) if method==LITE else None
            if c['mode']=='late':
                data=[v['late_arrival'] for v in vs]
                z.update(adopted=sum(v['delay'] is not None for v in data),
                         restricted_delay=st.mean(v['restricted'] for v in data),post_arrival=st.mean(v['post_arrival_regret'] for v in data))
            g[method]=z
        groups[k]=g
    return groups


def slopes(groups,cases):
    out={}
    for gap in ('fixed','shrinking'):
        for schedule in ('balanced','dyadic','late'):
            for axis,values in [('A',[8,32,128]),('K',[17,65,257])]:
                keys=[f'C/{a}/101/{gap}/{schedule}' if axis=='A' else f'C/64/{a}/{gap}/{schedule}' for a in values]
                out[f'{gap}/{schedule}/{axis}']={p:float(np.polyfit(np.log(values),np.log([groups[k][p]['regret'] for k in keys]),1)[0]) for p in groups[keys[0]]}
    return out


def workers(fn,jobs,processes,deadline):
    pool=mp.get_context('fork').Pool(processes)
    try:
        it=pool.imap_unordered(fn,jobs,chunksize=1);res=[]
        for _ in jobs:res.append(it.next(timeout=max(.1,deadline-time.monotonic())))
        pool.close();pool.join();return res
    except BaseException:pool.terminate();pool.join();raise


def control_checks(lib):
    vals=[]
    for n in [1,7,40,180]:
        for k in sorted({0,n//3,n-1,n}):
            budget=2.;q=lib.inv_kl(n,k,budget);p=k/n
            if 0<q<1:
                actual=n*(xlogy(p,p/q)+xlogy(1-p,(1-p)/(1-q)))
                assert abs(actual-budget)<1e-8
            else:assert k==n
            vals.append([n,k,q])
    return vals


def main():
    global CASES,PATHS,TABLE,VAL,TEST,SINDEX,COINS,LIB,LOCK
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();now=time.monotonic();end=now+590
    work=HERE/('.smoke' if a.smoke else '.full');work.mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(work)
    prefix='smoke_' if a.smoke else 'results_'
    def result(tag,obj):save(HERE/(prefix+'t1_'+tag+'.json'),dict(smoke=a.smoke,python=platform.python_version(),**obj))
    LIB=build_kernel(work);audit=exact_audit();audit['kl_index_checks']=control_checks(LIB);result('vmat_audit',audit)
    print('exact VMAT checks passed',len(audit['checks']),flush=True)
    VAL=(711,) if a.smoke else VALID;TEST=(11,) if a.smoke else SEEDS
    allseeds=TEST+VAL;SINDEX={s:i for i,s in enumerate(allseeds)}
    CASES=make_cases(a.smoke);PATHS={};TABLE={};extras={}
    for k,c in CASES.items():
        for seed in allseeds:
            mu,path,z=instance(c,seed);TABLE[k]=mu;PATHS[k,seed]=path
            if seed in TEST:extras[k,seed]=z
            assert len(path)==c['T']
    COINS={}
    for block in 'BCD':
        T=max(c['T'] for c in CASES.values() if c['block']==block)
        A=max(c['A'] for c in CASES.values() if c['block']==block)
        COINS[block]=np.stack([np.random.default_rng([s,ord(block),194]).random((T,A),dtype=np.float32) for s in allseeds])
    batches={}
    for key,c in CASES.items():batches.setdefault(groupkey(c),[]).append(key)
    jobs=[(k,'tune') for g,k in batches.items() if g[-1]!='dec']
    tuning=workers(execute,jobs,a.workers,end);LOCK={k:v for rec,_ in tuning for k,v in rec.items()}
    save(work/'validation_lock.json',dict(validation_seeds=VAL,choices=LOCK))
    print('single-rate validation choices committed',len(LOCK),'cases',round(time.monotonic()-now,1),'s',flush=True)
    jobs=[]
    for (block,A,K,T,sub),keys in batches.items():
        methods=([PM] if sub=='dec' else ([LITE,IMM,TWO,SINGLE,GLR,ALL,KNOWN] if block=='B' else
               ([LITE,TWO,SINGLE,GLR,'SW-UCB','MASTER-UCB',ALL,KNOWN] if block=='C' else [PM,ALL,GLR,TWO,SINGLE])))
        jobs.extend((keys,method) for method in methods)
    tests=workers(execute,jobs,a.workers,end)
    rows=[r for batch,_ in tests for r in batch];groups=summaries(rows,CASES)
    for block,tag in [('B','compromise'),('C','scaling'),('D','dec_offset')]:
        kk={k:c for k,c in CASES.items() if c['block']==block}
        desc={k:dict(config=c,means=TABLE[k].tolist(),streams={str(s):dict(path=encode_path(PATHS[k,s]),**extras[k,s]) for s in TEST}) for k,c in kk.items()}
        if block in ('B','C'):
            for k,entry in desc.items():
                entry['lite_parameters']=parameters(kk[k]['T'],kk[k]['A'],2,kk[k]['K']-1,True)
        else:
            for k,entry in desc.items():
                if kk[k]['mode']=='offset':
                    mu=TABLE[k];entry['m_card']=1 if all(np.unique(mu[:,a]).size==len(mu) for a in range(len(mu))) else None
                    entry['optimal_gap']=float(np.min(np.diff(np.sort(mu,axis=1)[:,-2:],axis=1)))
        obj=dict(seeds=TEST,validation_seeds=VAL,definitions=desc,
            tuning={k:LOCK[k] for k in kk if k in LOCK},summary={k:groups[k] for k in kk},
            runs=[r for r in rows if r['case'] in kk],job_times=[t for _,t in tests+tuning if t['batch'] in kk])
        if block=='C':obj['loglog_slopes']=slopes(groups,CASES)
        if block=='D':
            values=dict(workers(dec_job,[(k,a.smoke) for k in libraries()],min(4,a.workers),end))
            T=next(iter(kk.values()))['T'];L=128;m=4;ell=np.arange(L+1)
            logpaths=float(math.log(m)+logsumexp(gammaln(T)-gammaln(ell+1)-gammaln(T-ell)+ell*math.log(m-1)))
            for name,z in values.items():
                z['complexity']=math.sqrt(z['d0_estimate']*T*logpaths)
                z['mean_regret']=groups['D/dec/'+name][PM]['regret']
            def correlations(names):
                x=[values[n]['complexity'] for n in names];y=[values[n]['mean_regret'] for n in names]
                return dict(pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic))
            obj.update(dec=values,log_path_count=logpaths,correlation=correlations(list(values)),
                       correlation_without_common=correlations([n for n in values if n!='common_optimum']))
            obj['offset_slopes']={gap:{m:float(np.polyfit(np.log([4,8,16,32]),np.log([groups[f'D/offset/{A}/{gap}'][m]['regret'] for A in [4,8,16,32]]),1)[0])
                               for m in groups['D/offset/4/'+gap]} for gap in ['fixed','shrinking']}
        obj['elapsed_s_at_write']=time.monotonic()-now;result(tag,obj)
    print('all blocks complete',len(rows),'held-out trajectories',round(time.monotonic()-now,2),'seconds',flush=True)


if __name__=='__main__':main()

