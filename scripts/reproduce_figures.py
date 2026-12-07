"""Reproduce Figures 3, 4, and 5 (vector PDFs and 300-DPI PNGs) from archived experiment results."""
import base64
import json
import math
import os
import sys
import tempfile
import zlib
from pathlib import Path

REPO=Path(__file__).resolve().parent.parent
EXP=REPO/'results'
ROOT=REPO/'figures'
ROOT.mkdir(parents=True,exist_ok=True)
_CACHE=tempfile.TemporaryDirectory(dir=ROOT)
os.environ['MPLCONFIGDIR']=_CACHE.name
sys.dont_write_bytecode=True
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import pymupdf as fitz

DPI=300
FONT_PT=9.0
WIDTH,HEIGHT=6.0,2.88
BIN=2500
K=1000
INK='#23292d'; GRID='#d9dfe1'
BLUE='#0072B2'; TEAL='#00866a'; ORANGE='#cf5b13'; PURPLE='#8e6893'
GREY='#65737b'; SKY='#6aa6bd'; GOLD='#d69a2c'; DARK='#303c46'
TWO='Two-rate-mTS'; SINGLE='Tuned-single-mTS'; ST='Stationary-TS'; CONST='Best constant'
PROTO='Known-prototype-mTS'; GLR='GLR-klUCB'
LIN='Two-Rate-LinTS'; NEU='Two-Rate-NeuralTS'; TUN='Tuned-Single-LinTS'; SW='SW-LinUCB'
ORACLE='Known-Library-Oracle-LinTS'
ONLINE='Online-LinTS'
STYLE={
    TWO:(BLUE,'o','Two-rate mTS'), SINGLE:(ORANGE,'s','Tuned single mTS'), ST:(TEAL,'^','Stationary TS'),
    CONST:(DARK,'D','Best constant'), GLR:(PURPLE,'v','GLR-klUCB'),
    'SW-UCB':(SKY,'P','SW-UCB'),'MASTER-UCB':(GOLD,'X','MASTER-UCB'),
    PROTO:(DARK,'^','Known-prototype mTS'), ONLINE:(GREY,'h','Online LinTS'),
    NEU:(TEAL,'^','Two-rate NeuralTS'), LIN:(BLUE,'o','Two-rate LinTS'), TUN:(ORANGE,'s','Tuned single LinTS'),
    SW:(PURPLE,'D','SW-LinUCB'),'DyClu':(SKY,'v','Residual-Pool LinUCB'),
    'GLR-LinUCB':('#b986aa','P','CUSUM-LinUCB'),'MASTER-LinUCB':(GOLD,'X','MASTER-LinUCB'),
    ORACLE:(DARK,'h','Known-library oracle')}
AUDIT={}
CAPTIONS={}
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':FONT_PT,
    'axes.labelsize':FONT_PT,'xtick.labelsize':FONT_PT,'ytick.labelsize':FONT_PT,'legend.fontsize':FONT_PT,
    'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':GREY,
    'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.axisbelow':True,
    'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.4,'ytick.major.size':2.4,
    'xtick.major.pad':2,'ytick.major.pad':2,'pdf.fonttype':42,'ps.fonttype':42,
    'mathtext.fontset':'dejavusans','legend.frameon':False,'lines.linewidth':1.05,
    'savefig.facecolor':'white','figure.facecolor':'white'})


def read(path):
    return json.loads((EXP/path).read_text())


def check(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-8,rtol=1.e-10)


def record(key,values):
    AUDIT[key]=values


def text(fig,x,y,label,**kwargs):
    return fig.text(x/WIDTH,y/HEIGHT,label,va='center',**kwargs)


def axes(fig,x,y,w,h,grid=True):
    ax=fig.add_axes([x/WIDTH,y/HEIGHT,w/WIDTH,h/HEIGHT])
    if grid:ax.grid(axis='y',color=GRID,lw=.45)
    return ax


def cap(fig,x,y,letter,setting):
    text(fig,x,y,'('+letter+')',fontweight='bold',fontsize=9.2)
    text(fig,x+.25,y,setting,fontsize=FONT_PT)


def line_handle(m):
    col,mk,label=STYLE[m]
    return Line2D([],[],color=col,marker=mk,ms=3.4,lw=1.15,
                  ls='--' if m==CONST else '-',label=label)


def legend(fig,handles,x,y,cols,expand=False):
    if expand:
        # Matplotlib fills a legend column first; keep the printed rows in bar order.
        handles=[h for j in range(cols) for h in handles[j::cols]]
    lg=fig.legend(handles=handles,ncols=cols,loc='upper left',
                  bbox_to_anchor=(x/WIDTH,y/HEIGHT,1-2*x/WIDTH,0) if expand else (x/WIDTH,y/HEIGHT),
                  mode='expand' if expand else None,bbox_transform=fig.transFigure,
                  handlelength=1.10,handletextpad=.32,columnspacing=.9,
                  labelspacing=.40,borderaxespad=0,borderpad=0,fontsize=FONT_PT)
    return lg


def bar_panel(fig,rect,methods,tags,stats,dataset_names,y_ticks):
    ax=axes(fig,*rect)
    centers=np.array([0.,1.,2.23,3.23]);width=.82/len(methods)
    for i,m in enumerate(methods):
        y=np.array([stats[tag][m]['mean'] for tag in tags])/K
        e=np.array([stats[tag][m]['sd'] for tag in tags])/K
        b=ax.bar(centers+(i-(len(methods)-1)/2)*width,y,width*.96,color=STYLE[m][0],
                 yerr=e,error_kw=dict(ecolor=INK,elinewidth=.48,capsize=.8,capthick=.48),zorder=3)
        check([r.get_height() for r in b],y)
        check([p[:,1] for p in b.errorbar.lines[2][0].get_segments()],np.column_stack([y-e,y+e]))
    ax.set_xlim(-.52,centers[-1]+.52)
    for tag in tags:
        assert max(stats[tag][m]['mean']+stats[tag][m]['sd'] for m in methods)/K<y_ticks[-1]
    ax.set_ylim(0,y_ticks[-1]);ax.set_yticks(y_ticks)
    ax.set_xticks(centers,['C','O','C','O']);ax.tick_params(axis='x',length=0,pad=2)
    for pos,label in zip([centers[:2].mean(),centers[2:].mean()],dataset_names):
        ax.annotate(label,xy=(pos,0),xycoords=('data','axes fraction'),xytext=(0,-13),
                    textcoords='offset points',ha='center',va='top',fontsize=FONT_PT)
    return ax


def source_stats(rows,ref):
    a=np.array([r['regret'] for r in rows]);s=(a.mean(),a.std(ddof=1))
    check(s,[ref['mean'],ref.get('sample_sd',ref.get('sd'))])
    return dict(mean=float(s[0]),sd=float(s[1]),seed_values=a.tolist())


def fig3():
    b=read('tier1/results_t1_compromise.json');d=read('tier1/results_t1_dec_offset.json')
    case='B/64/exact-L';config=b['definitions'][case]['config']
    A,L=config['A'],config['K']-1
    methods=['ESMS-Imm','VMAT-Lite',GLR,'Known-2-FS',SINGLE,TWO]
    names=['ESMS-Imm','VMAT-Lite','GLR-klUCB','Known-2-FS','Tuned single','Two-rate']
    fig=plt.figure(figsize=(WIDTH,HEIGHT))
    cap(fig,.05,2.74,'a',f'Exact L = {L} · A = {A}');cap(fig,2.18,2.74,'b','Fixed gap')
    libraries=d['dec'];cap(fig,4.10,2.74,'c',f'{len(libraries)} libraries')
    legend(fig,[Patch(color=BLUE,label='Total'),Patch(color=GOLD,label='Post-window')],.07,2.62,2)
    legend(fig,[line_handle(m) for m in [PROTO,TWO,GLR]],2.20,2.62,1)
    ax=axes(fig,.89,.81,1.09,1.12,grid=False);ax.grid(axis='x',color=GRID,lw=.45)
    rr={m:[r for r in b['runs'] if r['case']==case and r['method']==m] for m in methods}
    vals={}
    for delta,key,col in [(-.18,'regret',BLUE),(.18,'post_window',GOLD)]:
        means=[np.mean([r[key] for r in rr[m]]) for m in methods]
        check(means,[b['summary'][case][m][key] for m in methods])
        bars=ax.barh(np.arange(len(methods))+delta,np.array(means)/K,.32,color=col)
        check([v.get_width() for v in bars],np.array(means)/K);vals[key]=dict(zip(methods,means))
    ax.set_yticks(np.arange(len(methods)),names);ax.invert_yaxis();ax.tick_params(axis='y',length=0)
    regret_ticks=np.arange(0,26,5)
    assert max(vals['regret'].values())/K<regret_ticks[-1]
    ax.set_xlabel('Regret (k)');ax.set_xticks(regret_ticks);ax.set_xlim(0,regret_ticks[-1])
    flood=[len(r['final_S']) for r in rr[methods[0]]];assert all(v==A for v in flood)
    lite=rr[methods[1]];sizes=[len(r['final_S']) for r in lite]
    optima=np.unique(np.argmax(b['definitions'][case]['means'],axis=1))
    assert len(optima)==2 and all(len(set(optima)-set(r['final_S']))==1 and r['peak_size']==len(r['final_S']) for r in lite)
    text(fig,.06,.31,f'Imm: flooded {flood[0]}/{A}')
    text(fig,.06,.12,f'Lite: size {np.mean(sizes):.1f}, missed 2nd opt.')
    record('3a',dict(A=A,L=L,means=vals,final_sizes={'ESMS-Imm':flood,'VMAT-Lite':sizes},optima=optima.tolist(),seeds=b['seeds']))
    bx=axes(fig,2.38,.81,1.37,1.12)
    fixed=sorted((defn['config']['A'],key) for key,defn in d['definitions'].items() if key.endswith('/fixed'))
    sizes=np.array([n for n,_ in fixed]);card={d['definitions'][key]['m_card'] for _,key in fixed};assert len(card)==1
    series={}
    for m in (PROTO,TWO,GLR):
        y=np.array([np.mean([r['regret'] for r in d['runs'] if r['case']==key and r['method']==m]) for _,key in fixed])
        check(y,[d['summary'][key][m]['regret'] for _,key in fixed])
        ln,=bx.plot(sizes,y/K,marker=STYLE[m][1],color=STYLE[m][0],ms=4,clip_on=False)
        check(ln.get_ydata()*K,y);series[m]=y.tolist()
    slope=np.polyfit(np.log(sizes),np.log(series[PROTO]),1)[0]
    check(slope,d['offset_slopes']['fixed'][PROTO]);bx.set_xscale('log',base=2);bx.set_yscale('log',base=2)
    bx.set_xticks(sizes,sizes);bx.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    bx.set_xlim(sizes.min()*.88,sizes.max()*1.12);bx.set_ylim(2,17)
    bx.set_yticks([2,4,8,16]);bx.set_xlabel('Regimes, M');text(fig,2.36,2.035,'Regret (k, log scale)')
    text(fig,2.12,.31,'Cardinality = '+str(next(iter(card))))
    text(fig,2.12,.12,f'Prototype slope {slope:.3f}')
    record('3b',dict(M=sizes.tolist(),means=series,m_card=next(iter(card)),prototype_slope=slope))
    cx=axes(fig,4.30,.81,1.56,1.12);xy={}
    for k,lib in libraries.items():
        tag='D/dec/'+k;T=d['definitions'][tag]['config']['T']
        X=math.sqrt(lib['d0_estimate']*T*d['log_path_count'])
        Y=np.mean([r['regret'] for r in d['runs'] if r['case']==tag and r['method']==PROTO])
        check([X,Y],[lib['complexity'],lib['mean_regret']]);xy[k]=(X,Y)
    Z=np.array(list(xy.values()))/K
    keep=np.array([k!='common_optimum' for k in xy])
    check(Z[~keep],[[0,0]])
    points=[(keep,TEAL,'D','Known-prototype mTS'),(~keep,ORANGE,'s','Common optimum (0, 0)')]
    legend_items=[]
    for mask,color,marker,label in points:
        dots=cx.scatter(Z[mask,0],Z[mask,1],s=20,c=color,marker=marker,zorder=3)
        check(dots.get_offsets(),Z[mask])
        legend_items.append(Line2D([],[],color=color,marker=marker,ms=4,ls='none',label=label))
    legend(fig,legend_items,4.08,2.62,1)
    assert Z[:,0].max()<6 and Z[:,1].max()<4
    cx.set_xlim(-.25,6);cx.set_ylim(-.19,4)
    cx.set_xlabel('DEC complexity (k)',labelpad=0);text(fig,4.27,2.035,'Prototype regret (k)')
    cx.set_xticks([0,2,4,6]);cx.set_yticks(range(5))
    for key,label,offset in [('informative_sensors','Sensors',(-42,6)),('strong_disjoint','Strong disjoint',(-91,-1))]:
        px,py=np.array(xy[key])/K
        cx.annotate(label,(px,py),xytext=offset,textcoords='offset points',fontsize=FONT_PT,
                    arrowprops=dict(arrowstyle='-',lw=.55,color=GREY,shrinkA=1,shrinkB=3),va='center')
    corr=np.corrcoef(Z.T)[0,1]
    trimmed=np.corrcoef(Z[keep].T)[0,1];check([corr,trimmed],[d['correlation']['pearson'],d['correlation_without_common']['pearson']])
    text(fig,4.07,.31,f'Pearson r = {corr:.3f}')
    text(fig,4.07,.12,f'Excl. common: r = {trimmed:.3f}')
    record('3c',dict(complexity_regret=xy,pearson=corr,pearson_without_common=trimmed))
    CAPTIONS['fig3_tier1_theory']=f"Mean pseudo-regret over {len(b['seeds'])} seeds. (a) Post-window and full-horizon regret in the exact-switch compromise benchmark. (b) Fixed-gap offsets on log–log axes; the annotated slope fits known-prototype mTS. (c) DEC diagnostic versus known-prototype mTS regret, one point per library; correlation is descriptive." + ' The cardinality measure is $m_{\\mathrm{card}}$ and the DEC complexity is $\\sqrt{\\hat d_0 T\\log |\\mathcal S_L|}$.'
    return fig


def fig4():
    data={n:read(f'tier2/results_t2_{n}.json') for n in ('movielens','kuairec','ablations','stationary_ts')}
    stat=data['stationary_ts'];primary=[f'{ds}/5/100/200/{world}' for ds in ('movielens','kuairec') for world in ('closed','open')]
    methods=[ST,TWO,SINGLE,GLR,'SW-UCB','MASTER-UCB',PROTO]
    def method_stat(tag,m):
        if m==ST:
            s=stat['cases'][tag]
            return source_stats(s['run']['rows'],s['stationary']['regret'])
        c=data[tag.split('/')[0]]['cases'][tag]
        return source_stats(c['runs'][c['methods'][m]]['rows'],c['summary'][m]['regret'])
    by_tag={tag:{m:method_stat(tag,m) for m in methods} for tag in primary}
    record('4a',by_tag)
    fig=plt.figure(figsize=(WIDTH,HEIGHT))
    handles=[line_handle(m) if m in (ST,TWO,SINGLE,CONST) else
             Patch(color=STYLE[m][0],
                   label='Known-proto mTS' if m==PROTO else STYLE[m][2])
             for m in methods+[CONST]]
    legend(fig,handles,.07,2.84,4,expand=True)
    _,primary_m,primary_a,primary_l,_=primary[0].split('/')
    cap(fig,.06,2.45,'a',f'A = {primary_a}, M = {primary_m}');cap(fig,2.13,2.45,'b','MovieLens');cap(fig,4.09,2.45,'c','Budget sensitivity')
    bar_panel(fig,(.36,.70,1.53,1.36),methods,primary,by_tag,['MovieLens','KuaiRec'],range(0,41,10))
    text(fig,.27,2.21,'Regret (k), mean ± SD')
    text(fig,.10,.25,'C / O = closed / open')
    text(fig,.10,.09,f'L = {primary_l} · {len(stat["test_seeds"])} seeds')
    sweep={}
    top=2.06
    bottom=.70
    sweep_height=(top-bottom-.14)/2
    for j,world in enumerate(('closed','open')):
        selected=sorted((int(t.split('/')[2]),t) for t in data['movielens']['cases']
                        if t.split('/')[1]=='5' and t.endswith('/200/'+world))
        xs=np.array([a for a,t in selected]);arr={m:[] for m in (TWO,ST,SINGLE,CONST)}
        for a,t in selected:
            for m in (TWO,ST,SINGLE):arr[m].append(method_stat(t,m)['mean'])
            z=data['movielens'];mu=np.array(z['table']['tables']['5']['means'])[:,:a];static=[]
            for seed in z['test_seeds']:
                stream=z['streams'][f'5/200/{world}/{seed}']
                states=np.asarray(stream['regimes']);dur=np.asarray(stream['durations'])
                # Ex post best single arm for this seed's regime durations.
                const=np.max(mu[states],axis=1)@dur-np.max(dur@mu[states])
                weights=np.bincount(states,weights=dur,minlength=len(mu))
                check(const, np.min(weights@(mu.max(axis=1)[:,None]-mu)))
                static.append(float(const))
            arr[CONST].append(np.mean(static))
        sweep[world]=dict(arms=xs.tolist(),means=arr)
        ax=axes(fig,2.29,top-sweep_height if j==0 else bottom,1.48,sweep_height)
        for m,y in arr.items():
            col,mk,_=STYLE[m]
            artist,=ax.plot(xs,np.array(y)/K,marker=mk,markersize=3.35,color=col,ls='--' if m==CONST else '-',
                            lw=1.05,zorder=3)
            check(artist.get_ydata()*K,y);check(artist.get_xdata(),xs)
        ticks=[1,2,5,10,20]
        assert min(min(y) for y in arr.values())/K>ticks[0] and max(max(y) for y in arr.values())/K<ticks[-1]
        ax.set_xscale('log');ax.set_yscale('log');ax.set_ylim(1,20);ax.set_xlim(xs[0]*.89,xs[-1]*1.15)
        ax.set_yticks(ticks,[str(y) for y in ticks]);ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.xaxis.set_minor_locator(ticker.NullLocator());ax.set_xticks(xs,xs)
        ax.text(.015,.95,world.capitalize(),transform=ax.transAxes,va='top',fontsize=FONT_PT)
        if j==0:ax.tick_params(labelbottom=False)
        else:ax.set_xlabel('Arms, A');ax.tick_params(axis='x',labelsize=FONT_PT)
    text(fig,2.28,2.21,'Regret (k), log scale')
    record('4b',sweep)
    heads=[f'{ds}/{m}/100/200/{s}' for m in (5,8) for ds in ('movielens','kuairec') for s in ('closed','open')]
    first=data['ablations']['cases'][heads[0]]
    coords=sorted(tuple(map(float,k.split('/')[1:])) for k in first['methods'] if k.startswith('miss/'))
    ls=sorted({x for x,y in coords});ms=sorted({y for x,y in coords})
    mat=np.zeros((len(heads),len(coords)));marks=np.zeros_like(mat,dtype=int);cells={}
    for i,tag in enumerate(heads):
        ab=data['ablations']['cases'][tag];ds=tag.split('/')[0];case=data[ds]['cases'][tag]
        ref=case['runs'][case['methods'][SINGLE]]['rows'];cells[tag]={}
        boot=np.random.default_rng(data[ds]['bootstrap_seed']).integers(len(ref),size=(data[ds]['bootstrap_draws'],len(ref)))
        for j,(lh,mh) in enumerate(coords):
            key=f'miss/{lh:g}/{mh:g}';rows=ab['runs'][ab['methods'][key]]['rows']
            assert [r['seed'] for r in rows]==[r['seed'] for r in ref]
            delta=np.array([r['regret']-s['regret'] for r,s in zip(rows,ref,strict=True)])
            lo,hi=np.quantile(delta[boot].mean(1),[.025,.975])
            mat[i,j]=delta.mean()/K;marks[i,j]=1 if lo>0 else -1 if hi<0 else 0
            checked=stat['misspecification']['cells'][tag][key]
            check([mat[i,j]*K,lo,hi],[checked['mean'],*checked['ci95']])
            assert checked['outcome']=={-1:'win',0:'inconclusive',1:'loss'}[marks[i,j]]
            cells[tag][key]=dict(delta=float(delta.mean()),ci95=[lo,hi],decision=checked['outcome'])
    ax=axes(fig,4.29,bottom,1.34,top-bottom,False)
    bound=max(1,math.ceil(np.max(abs(mat))))
    cmap=colors.LinearSegmentedColormap.from_list('regret',['#236799','#f5f4ec','#b45219'])
    group_gap=.21
    starts=np.arange(len(ls))*(len(ms)+group_gap)
    centers=np.concatenate([start+np.arange(len(ms))+.5 for start in starts])
    for j,start in enumerate(starts):
        block=mat[:,j*len(ms):(j+1)*len(ms)]
        mesh=ax.pcolormesh(start+np.arange(len(ms)+1),np.arange(len(heads)+1),block,
                           cmap=cmap,norm=colors.Normalize(-bound,bound),edgecolors='white',linewidth=.25)
        check(mesh.get_array(),block)
    ax.set_xlim(0,starts[-1]+len(ms));ax.invert_yaxis();ax.spines[:].set_visible(False)
    for y,x in np.argwhere(marks==0):ax.plot(centers[x],y+.5,marker='o',mfc='none',mec=INK,mew=.8,ms=3.6)
    for y,x in np.argwhere(marks==1):ax.plot(centers[x],y+.5,marker='x',color=INK,mew=1.15,ms=5)
    for i in range(2,len(heads),2):ax.axhline(i,color='white',lw=1.0)
    ax.set_yticks(np.arange(len(heads))+.5,[('ML' if t.startswith('movie') else 'KR')+' '+t.split('/')[1]+t.split('/')[-1][0].upper() for t in heads])
    def mult(v):return '½' if v==.5 else '¼' if v==.25 else f'{v:g}'
    ax.set_xticks(centers,[mult(m) for l,m in coords])
    ax.tick_params(length=0,pad=2,labelsize=FONT_PT)
    for start,l in zip(starts,ls,strict=True):
        ax.text(start+len(ms)/2,1.02,mult(l)+'L' if l!=1 else 'L',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=FONT_PT)
    ax.set_xlabel('Regime multiplier',labelpad=2)
    count={k:int((marks==val).sum()) for k,val in [('W',-1),('I',0),('L',1)]}
    for k,label in [('W','win'),('I','inconclusive'),('L','loss')]:assert count[k]==stat['misspecification']['counts']['combined'][label]
    text(fig,4.09,2.30,f'{count["W"]} W    ○ {count["I"]} I    × {count["L"]} L')
    cbax=axes(fig,5.70,bottom,.058,top-bottom,False)
    cb=fig.colorbar(mesh,cax=cbax,ticks=[-bound,0,bound])
    cb.outline.set_visible(False);cb.ax.tick_params(length=1.5,pad=1);cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face');cb.solids.set_linewidth(.25)
    text(fig,5.67,2.20,'Δ (k)',fontsize=FONT_PT)
    text(fig,2.16,.25,'ML = MovieLens');text(fig,2.16,.09,'KR = KuaiRec')
    losses=[(tag,key) for tag,group in cells.items() for key,r in group.items() if r['decision']=='loss']
    record('4c',dict(cells=cells,counts=count,loss_cells=losses,field='budgeted two-rate minus validation-locked single-rate regret'))
    CAPTIONS['fig4_tier2_real_mab']=f"Real reward tables, {len(stat['test_seeds'])} paired seeds. (a) At {primary_a} arms, {primary_m} regimes and {primary_l} switches, each group shows mean total regret with one sample SD. Bar order follows the legend across rows. Known-proto mTS is the unpadded known-prototype oracle. (b) Both axes are logarithmic. Best constant is the single arm minimizing cumulative pseudo-regret for each realized regime schedule. (c) ML and KR identify the datasets. The row suffix gives regime count and closed/open stream. Column blocks are supplied switch budgets, with regime-budget multipliers within each block. Color gives mean regret of budgeted two-rate mTS minus tuned single-rate mTS with its hazard fixed on validation seeds, in thousands. Negative values favor two-rate. Symbols classify paired 95% seed-bootstrap intervals. Circles include zero, crosses lie wholly above zero, and unmarked cells lie wholly below zero."
    arms=sweep['closed']['arms']
    for world,series in sweep.items():
        curves=series['means']
        assert curves[TWO][0]<min(curves[ST][0],curves[CONST][0])
        assert all(a>b for a,b in zip(curves[TWO][-2:],curves[ST][-2:],strict=True))
        if world=='closed':
            middle=stat['cases'][f'movielens/{primary_m}/{arms[1]}/{primary_l}/{world}']
            assert middle['contrasts']['two_rate_minus_stationary']['regret']['ci95'][1]<0
    CAPTIONS['fig4_tier2_real_mab']+=f" At A={arms[0]}, two-rate has lower mean regret than both stationary TS and the hindsight constant in both streams. At A={arms[1]} closed, its paired interval against stationary TS is below zero. Stationary TS has lower mean regret at A={arms[-2]} and {arms[-1]}."
    return fig


def rolling_from_json(raw,verified,tag,methods):
    """Score the action traces using reward-bit constraints on recurring context positions.

    A failure implies a tape coin at least as large as the low reward probability;
    a success implies one smaller than the high probability. Between those observed
    bounds the reward bit equals correctness. Intersect the resulting class sets
    for each recurring image. Assert each requested action is uniquely scoreable.
    The inferred hits must reproduce the saved reward bits and accuracy totals.
    """
    sys.path.insert(0,str(REPO/'experiments/tier3b'))
    import exp_tier3b as runner
    gate=read('tier3a/results_t3_gate0.json')
    ds,world=tag.split('/');N=int(gate['probe'][ds]['stream_pool'])
    perms=np.array(gate['permutations']);inv=perms.argsort(axis=1);A=perms.shape[1]
    T=raw['horizon'];L=raw['switches'];ts=np.arange(T);allbits=(1<<A)-1
    possible=np.full(N,allbits,np.uint32)
    placeholder=dict(stream=np.arange(N),y=np.zeros(N,dtype=int))
    seeds=raw['heldout_seeds'];streams={};changes=[]
    for mode in ('closed','open'):
        key=ds+'/'+mode;groups=list(raw['cases'][key].values())+list(raw['tuning'][key]['rows'].values())
        if key==raw['ablation']['setting']:groups+=list(raw['ablation']['floor8'].values())
        for seed in seeds+raw['validation_seeds']:
            ids,state,_,coins=runner.trajectory(placeholder,mode,seed,T,L)
            for group in groups:
                for row in group:
                    if row['seed']!=seed:continue
                    arm=runner.unpack(row['actions']);y=runner.unpack(row['rewards']).astype(bool)
                    u=coins[ts,arm];informative=(u>=u[~y].min())&(u<=u[y].max())
                    bits=np.left_shift(np.uint32(1),inv[state,arm].astype(np.uint32))
                    constraints=np.where(y,bits,allbits^bits)
                    np.bitwise_and.at(possible,ids[informative],constraints[informative])
            if mode==world and seed in seeds:
                streams[seed]=(ids,state,coins)
                first=np.flatnonzero(~np.isin(state,np.unique(state[:T//2])))[0];changes.append(int(first))
    assert (possible>0).all() and len(set(changes))==1 and T%BIN==0
    data={};elig=(possible&(possible-1))==0
    for m in methods:
        rates=[]
        for row in raw['cases'][tag][m]:
            seed=row['seed'];ids,state,coins=streams[seed];arm=runner.unpack(row['actions'])
            bits=np.left_shift(np.uint32(1),inv[state,arm].astype(np.uint32))
            compatible=(possible[ids]&bits)!=0
            assert np.all(elig[ids]|~compatible),f'ambiguous plotted action for {seed} {m}'
            hit=compatible
            rates.append(hit.reshape(-1,BIN).mean(axis=1))
            check([hit.mean(),hit[T//2:].mean()],[row['accuracy'],row['late_accuracy']])
            assert np.array_equal(coins[ts,arm]<np.where(hit,.85,.10),runner.unpack(row['rewards']))
        arr=np.array(rates)*100
        check(arr.mean()/100,verified['means'][tag][m]['accuracy']['mean'])
        data[m]=dict(by_seed=arr.tolist(),mean=arr.mean(0).tolist(),
                     se=(arr.std(0,ddof=1)/math.sqrt(len(seeds))).tolist())
    record('5c',dict(bin_width=BIN,bin_edges=list(range(0,T+1,BIN)),introduction=changes[0],
           seeds=seeds,stream_pool=N,uniquely_classified_pool_positions=int(elig.sum()),ambiguous_plotted_hits=0,
           rows=data,independent_check='Archived full and late accuracy totals and the frozen reward-tape thresholds agree.'))
    return data,changes[0]


def fig5():
    raw=read('tier3b/results_t3b_contextual.json');v=read('tier3b/verified_statistics.json')
    assert raw['status']=='complete' and v['verified']
    methods=[NEU,LIN,TUN,ONLINE,SW,'DyClu','GLR-LinUCB','MASTER-LinUCB',ORACLE]
    plotted=[NEU,LIN,SW,TUN]
    for key in ('DyClu','GLR-LinUCB'):assert STYLE[key][2]==v['comparator_display_names'][key]
    tags=list(raw['cases'])
    assert tags==[f'cifar_{enc}/{mode}' for enc in ('resnet50','vit_b16') for mode in ('closed','open')]
    fig=plt.figure(figsize=(WIDTH,HEIGHT))
    legend(fig,[line_handle(m) if m in plotted else Patch(color=STYLE[m][0],label=STYLE[m][2]) for m in methods],.07,2.84,3,expand=True)
    cap(fig,.06,2.20,'a',f'Floor {raw["main_floor"]}');cap(fig,2.05,2.20,'b','ViT open · floors')
    cap(fig,4.06,2.20,'c','ViT open · online')
    by_tag={t:{m:source_stats(raw['cases'][t][m],v['means'][t][m]['regret']) for m in methods} for t in tags}
    bar_panel(fig,(.32,.76,1.61,1.15),methods,tags,by_tag,['ResNet-50','ViT-B/16'],range(0,81,20))
    text(fig,.29,2.04,'Regret (k), mean ± SD')
    text(fig,.07,.25,'C / O = closed / open');text(fig,.07,.09,f'{len(raw["heldout_seeds"])} paired seeds')
    n_main=sum(len(raw['cases'][t][m]) for t in tags for m in methods)
    assert all(set(raw['cases'][t])==set(methods) for t in tags)
    assert n_main==v['main_trajectories']
    record('5a',by_tag)
    ab=raw['ablation'];tag=ab['setting']
    floors=sorted(int(k[5:]) for k in ab if k.startswith('floor'))
    assert len(floors)==2
    control=ab['floor'+str(floors[0])]
    n_control=sum(map(len,control.values()))
    assert n_control==v['additional_floor8_trajectories']
    selected=raw['tuning'][tag]['gamma_times_T']
    assert selected==raw['switches']
    for floor in floors:
        rows=ab['floor'+str(floor)]
        for online,tuned in zip(rows[ONLINE],rows[TUN],strict=True):
            for key in ('seed','actions','rewards','regret','late_accuracy','rec','nov','diagnostics'):
                assert online[key]==tuned[key], (floor,key)
    ax=axes(fig,2.08,.76,.75,1.15,False);bx=axes(fig,3.08,.76,.73,1.15,False)
    for a in (ax,bx):
        a.set_ylim(-.48,2.70);a.set_yticks([]);a.spines['left'].set_visible(False);a.grid(axis='x',color=GRID,lw=.45)
    text(fig,2.07,2.04,'Regret (k)');text(fig,3.06,2.04,'Late acc. (%)')
    values={}
    for rank,(m,short) in enumerate([(TUN,'Single'),(LIN,'Two-rate'),(NEU,'Neural')]):
        rows=[ab['floor'+str(f)][m] for f in floors];assert [r['seed'] for r in rows[0]]==[r['seed'] for r in rows[1]]==raw['heldout_seeds']
        vals={}
        for key in ('regret','late_accuracy','evictions'):
            z=np.array([[r['diagnostics'][key] if key=='evictions' else r[key] for r in group] for group in rows])
            means=z.mean(axis=1);delta=np.mean(z[1]-z[0])
            ref=v['floor_ablation'][m]
            check(means,[ref[str(f)][key]['mean'] for f in floors])
            check(delta,ref['paired132_minus_8'][key]['mean']);vals[key]=dict(means=means.tolist(),delta=delta)
        values[m]=vals;yy=2.2-rank
        background=dict(facecolor='white',edgecolor='none',pad=.2)
        ax.text(.5,yy+.29,short,transform=ax.get_yaxis_transform(),ha='center',va='center',bbox=background)
        for plot,key,scale,change in [(ax,'regret',1/K,vals['regret']['delta']/K),
                                      (bx,'late_accuracy',100,vals['evictions']['delta'])]:
            ends=np.array(vals[key]['means'])*scale
            line,=plot.plot(ends,[yy,yy],color=STYLE[m][0],lw=1.5)
            check(line.get_xdata(),ends)
            for i,value in enumerate(ends):
                plot.plot(value,yy,marker='o',mec=STYLE[m][0],mfc='white' if i==0 else STYLE[m][0],mew=.8,ms=3.2)
            unit='k' if key=='regret' else ''
            plot.text(.5,yy-.32,f'{change:+.1f}{unit}'.replace('-','−'),transform=plot.get_yaxis_transform(),
                      ha='center',va='center',bbox=background)
    ax.set_xlim(39,72);ax.set_xticks([40,55,70]);bx.set_xlim(-1,52);bx.set_xticks([0,25,50])
    text(fig,2.02,.46,'○ '+str(floors[0])+'    ● '+str(floors[1])+' observations')
    text(fig,2.08,.23,'Δ regret');text(fig,3.08,.23,'Δ evictions')
    record('5b',dict(floors=floors,values=values,online_matches_tuned=True,validation_gamma_T=selected,
                     main_trajectories=n_main,control_trajectories=n_control))
    rolling,intro=rolling_from_json(raw,v,tag,plotted)
    cx=axes(fig,4.25,.76,1.59,1.15)
    centers=(np.arange(BIN/2,raw['horizon'],BIN))/K
    max_upper=0
    for m in (SW,TUN,LIN,NEU):
        z=rolling[m];mu=np.array(z['mean']);err=np.array(z['se']);col,mk,_=STYLE[m]
        band=cx.fill_between(centers,mu-err,mu+err,color=col,alpha=.15,linewidth=0)
        vertices=band.get_paths()[0].vertices
        seed_bins=np.asarray(z['by_seed'])
        reference_se=np.sqrt(((seed_bins-seed_bins.mean(0))**2).sum(0)/(len(seed_bins)*(len(seed_bins)-1)))
        check(err,reference_se)
        max_upper=max(max_upper,float(np.max(mu+err)))
        for j,center in enumerate(centers):
            at_x=vertices[vertices[:,0]==center,1]
            check([at_x.min(),at_x.max()],[mu[j]-reference_se[j],mu[j]+reference_se[j]])
        ln,=cx.plot(centers,mu,color=col,linewidth=1.05,marker=mk,markersize=2.5,markevery=5)
        check(ln.get_ydata(),mu);check(ln.get_xdata(),centers)
    cx.axvline(intro/K,color=GREY,linestyle=(0,(2,2)),lw=.8,zorder=0)
    assert max_upper<80
    cx.set_xlim(0,raw['horizon']/K);cx.set_ylim(0,80);cx.set_yticks(range(0,81,20))
    cx.set_xticks(np.array([0,intro,raw['horizon']])/K)
    cx.set_xlabel('Rounds (k)');text(fig,4.15,2.04,'Accuracy (%)')
    text(fig,4.05,.25,f'{BIN:,}-round bins · ±1 SE');text(fig,4.05,.09,f'New regimes at {intro/K:g}k')
    CAPTIONS['fig5_tier3_contextual']=(
        f"Means across {len(raw['heldout_seeds'])} paired CIFAR-100 seeds. "
        f"(a) All {len(methods)} policies ({n_main} trajectories) at floor {raw['main_floor']}. Bars show dynamic pseudo-regret with one sample SD. "
        f"(b) Hollow and filled endpoints denote floors {floors[0]} and {floors[1]}. Labels give high minus low regret (thousands) and evictions at fixed horizon and hazards. "
        f"Online LinTS shares the tuned-single trace at both floors on ViT open because validation selected $\\gamma T = {selected:g} = L$. "
        f"The three displayed comparisons account for four library learners and {n_control} floor-{floors[0]} control trajectories. "
        f"(c) {', '.join(STYLE[m][2] for m in plotted[:-1])}, and {STYLE[plotted[-1]][2]} are four representative policies from (a). "
        f"Correct routing actions are averaged in consecutive {BIN:,}-round bins with one SE. The vertical line marks the first novel regime."
    )
    return fig


def save(fig,name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for lg in fig.legends:
        bb=lg.get_window_extent(renderer)
        assert fig.bbox.contains(bb.x0,bb.y0) and fig.bbox.contains(bb.x1,bb.y1), (name,'legend outside page',bb.bounds)
        assert not any(bb.overlaps(ax.bbox) for ax in fig.axes), (name,'legend intersects data rectangle')
    for suffix in ('pdf','png'):
        f=ROOT/(name+'.'+suffix)
        meta={'Title':name,'Subject':CAPTIONS[name]} if suffix=='pdf' else {'Description':CAPTIONS[name]}
        fig.savefig(f,dpi=DPI,metadata=meta,pad_inches=0)
        assert f.stat().st_size>0
    with fitz.open(ROOT/(name+'.pdf')) as doc:
        assert len(doc)==1
        page=doc[0];np.testing.assert_allclose([page.rect.width,page.rect.height],[WIDTH*72,HEIGHT*72],atol=1e-5,rtol=0)
        assert not page.get_images(full=True) and page.get_drawings() and page.get_fonts()
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    if not span['text'].strip():continue
                    bb=fitz.Rect(span['bbox'])
                    assert page.rect.x0-.4<=bb.x0 and bb.x1<=page.rect.x1+.4 and -.4<=bb.y0 and bb.y1<=page.rect.y1+.4,(name,span['text'],bb)
        spans=[span for span in page.get_texttrace()
               if any(chr(char[0]).strip() for char in span['chars'])]
        sizes=sorted({round(span['size'],5) for span in spans})
        assert sizes and min(sizes)>=FONT_PT, (name,'PDF font below minimum',sizes)
        boxes=[fitz.Rect(span['bbox']) for span in spans]
        for i,box in enumerate(boxes):
            for previous in boxes[:i]:
                intersection=box & previous
                # MuPDF may split a ligature from its word and include a tiny kerning overhang.
                assert intersection.is_empty or min(intersection.width,intersection.height)<.05, (name,box,previous)
        vector_paths=len(page.get_drawings());fonts=sorted({f[3] for f in page.get_fonts()})
    with Image.open(ROOT/(name+'.png')) as im:
        im.load();assert im.size==(round(WIDTH*DPI),round(HEIGHT*DPI));check(np.round(im.info['dpi']),[DPI,DPI])
        ink=np.asarray(im.convert('L'))<180;assert ink.sum()>0 and ink[0,:].sum()+ink[-1,:].sum()+ink[:,0].sum()+ink[:,-1].sum()==0
    record(name,dict(caption=CAPTIONS[name],pdf_inches=[WIDTH,HEIGHT],png_dpi=DPI,vector_paths=vector_paths,embedded_fonts=fonts,text_sizes_pt=sizes,image_objects=0))
    plt.close(fig)


def main():
    for name,build in [('fig3_tier1_theory',fig3),('fig4_tier2_real_mab',fig4),('fig5_tier3_contextual',fig5)]:
        save(build(),name);print(name,'validated',flush=True)
    with (ROOT/'latex_includes.tex').open('w') as tex:
        print('% Include graphicx and add the figure directory to your graphics search path.',file=tex)
        for name,caption in CAPTIONS.items():
            caption=caption.replace('±',r'$\pm$').replace('%',r'\%')
            print(r'\begin{figure}[tb]',r'  \centering',
                  r'  \includegraphics[width=\linewidth]{'+name+'.pdf}',
                  r'  \caption{'+caption+'}',r'  \label{fig:'+name+'}',r'\end{figure}','',
                  sep='\n',file=tex)
    with (ROOT/'verification.log').open('w') as out:
        print('PASS · All plotted performance values and numerical annotations were calculated from experiment records.',file=out)
        print('Sources relative to results/: Tier 1 results_t1_compromise.json and results_t1_dec_offset.json; Tier 2 results_t2_{movielens,kuairec,ablations,stationary_ts}.json; Tier 3B results_t3b_contextual.json and verified_statistics.json; Tier 3A results_t3_gate0.json.',file=out)
        print('3a–c: seed means vs saved summaries, final sets vs true optima, log–log slope, DEC formula and both Pearson correlations checked.',file=out)
        print('4a–c: all mean/SD bars and errorbar endpoints checked, per-seed hindsight minimum independently calculated two ways, all 72 paired 10,000-draw interval classifications and means checked against the stationary-TS audit.',file=out)
        print('5a–c: all nine main policies, all four library learners in the floor comparisons, and identical Online/tuned-single traces checked. Mean/SD bars, ablation means and paired changes cross-checked against verified_statistics.json. Bins reconstructed from archived actions and reward bits with the frozen replay routine. Full and late accuracies, chosen rewards and SE band endpoints verified.',file=out)
        print('PDF readback: one vector page each, embedded fonts, no raster image objects, and no text-span collisions at 0.05 pt tolerance. Text stays within trim. PNG readback: nonempty 300-DPI previews. External legends clear all data rectangles.',file=out)
        for name in CAPTIONS:
            sizes=AUDIT[name]['text_sizes_pt']
            print(f"{name}: PyMuPDF minimum {min(sizes):.2f} pt, sizes {sizes} pt, width {WIDTH:.2f} in, 0 JSON mismatches.",file=out)
        print(f'Matplotlib {mpl.__version__}; NumPy {np.__version__}. Data values below use original regret units except 5c, which is percentage accuracy.',file=out)
        json.dump(AUDIT,out,ensure_ascii=False,allow_nan=False,indent=2)
        print(file=out)


if __name__=='__main__':main()
