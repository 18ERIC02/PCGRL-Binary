"""Dựng hình trình chiếu từ dữ liệu đã kiểm toán và trace bản đồ 00."""
import argparse,base64,csv,io,json,sys
from pathlib import Path
from collections import Counter,defaultdict
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import colors as mc
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pcgrl_demo.geometry import exact_geometry
from pcgrl_demo.presentation import DISPLAY_NAMES as NAMES
P=list(NAMES); colors=["#127b72","#2461c5","#7940be","#ae4616"]
STEPS=[10240000,20480000,40960000];SEEDS=[42,1042,2042]
def draw(out):
    out.mkdir(exist_ok=True,parents=True)
    old=ROOT/'evaluation_40m_20261117_134534'
    data=[]
    for directory in [old,ROOT/'evaluation_wide_cnn_10240000']:
        with (directory/'episodes_recomputed.csv').open(encoding='utf-8-sig') as f:data.extend(csv.DictReader(f))
    agg=defaultdict(list)
    for r in data:agg[r['profile'],int(r['checkpoint_step']),int(r['budget_pct']),int(r['seed'])].append(int(r['success']))
    def k(p,st,b,seed=None):
        g=[v for s in ([seed] if seed else SEEDS) for v in agg[p,st,b,s]]
        assert len(g)==(40 if seed else 120)
        return sum(g)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#24354a','text.color':'#182e45','axes.titleweight':'bold','axes.titlecolor':'#173654','figure.facecolor':'white'})
    def save(fig,n):
        fig.savefig(out/f'image{n}.png',dpi=240,facecolor='white')
        plt.close(fig)
    def arr(p):
        with np.load(old/f'demo/mixed_{p}.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}
    fc=arr(P[2]);cn=arr(P[3])
    def frame(d,edit):return int(np.flatnonzero(d['cumulative_edits']==edit)[0])
    def maps(n,panels,ratio):
        fig,axes=plt.subplots(1,len(panels),figsize=(9,9/ratio),layout='constrained')
        for ax,(d,t,heading,paint,foot) in zip(axes,panels):
            board=d['maps'][t];geo=exact_geometry(np.asarray(board,dtype=np.uint8).tobytes())
            assert geo.regions==d['regions'][t] and geo.diameter==d['diameter_bfs'][t]
            rgb=np.tile(mc.to_rgb('#253a50'),(*board.shape,1))
            l=np.array(geo.labels).reshape(board.shape)
            order=[i for i,_ in Counter(l[l>=0]).most_common()]
            palette=['#faf3df','#aadcf0','#efb9c6','#f2cc87']
            for i,component in enumerate(order):rgb[l==component]=mc.to_rgb(palette[min(i,3)] if paint else palette[0])
            ax.imshow(rgb,interpolation='nearest')
            xy=np.array(geo.path_xy)
            ax.plot(xy[:,0],xy[:,1],color='#168170',lw=1.6)
            for tag,idx in zip('ST',(0,-1)):
                x,y=xy[idx];ax.scatter(x,y,s=38,c='#a03920',edgecolors='white',zorder=4);ax.text(x,y,tag,ha='center',va='center',fontsize=5.6,color='white',zorder=5,fontweight='bold')
            ax.set_xticks(np.arange(-.5,14,1),minor=True);ax.set_yticks(np.arange(-.5,14,1),minor=True);ax.grid(which='minor',color='#ffffff',lw=.30,alpha=.65)
            ax.tick_params(which='both',bottom=False,left=False,labelleft=False,labelbottom=False)
            ax.set_title(heading,fontsize=12,pad=5);ax.set_xlabel(foot,fontsize=10)
        save(fig,n)
    i19,i31=frame(fc,19),frame(fc,31)
    maps(3,[(fc,0,'Bản đồ 00 ban đầu',False,'20 vùng, 25 bước'),(fc,i19,'Wide - FullyConv sau 19 lần sửa',True,'4 vùng, 47 bước')],3060/1320)
    maps(4,[(fc,i19,'Lần sửa thứ 19',True,'4 vùng, 47 bước'),(fc,i31,'Lần sửa thứ 31',False,'1 vùng, 67 bước')],3060/1320)
    maps(11,[(fc,-1,NAMES[P[2]],False,'Đạt, 1 vùng, 67 bước'),(cn,-1,NAMES[P[3]],True,'Trượt, 3 vùng, 42 bước')],2160/1155)
    fig,ax=plt.subplots(figsize=(7.45,4.27),layout='constrained')
    budgets=list(range(0,101,10))
    for p,c in zip(P,colors):ax.plot(budgets,[k(p,STEPS[-1],b)*100/120 for b in budgets],'-o',ms=3,lw=1.9,color=c,label=NAMES[p])
    baseline=[max(k(p,0,b) for p in P[:3])*100/120 for b in budgets]
    ax.plot(budgets,baseline,':',lw=1.8,color='#586575',label='Ngẫu nhiên¹')
    ax.axhline(90,color='#7c6262',ls='--',lw=1,label='Ngưỡng 90%')
    ax.set(xticks=budgets,ylim=(-1,102),xlim=(-1,101),xlabel='Giới hạn sửa ô (%)',ylabel='Bản đồ đạt (%)');ax.grid(axis='y',color='#e3e8ed',lw=.7)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncols=3,fontsize=8.6,frameon=False);save(fig,8)
    fig,axs=plt.subplots(2,2,figsize=(8.25,4.18),layout='constrained',sharey=True);styles=[('#006ca5','--','o'),('#a33c87','-.','s'),('#39996c',':','^'),('#142c45','-','D')]
    for p,ax in zip(P,axs.flat):
        active=[st for st in STEPS if (p,st,20,42) in agg];xs=np.array(active)/1e6
        for sd,(cl,ls,mk) in zip([*SEEDS,None],styles):
            ax.plot(xs,[k(p,st,20,sd)*100/(40 if sd else 120) for st in active],color=cl,ls=ls,marker=mk,ms=3.6,lw=1.7 if sd is None else 1.0,clip_on=False,label=f'Seed {sd}' if sd else 'Gộp 120 bản đồ')
        ax.set(xticks=xs,xticklabels=[f'{x:.2f}'.replace('.',',') for x in xs],ylim=(0,100),xlim=(8,43.2),yticks=[0,50,100]);ax.tick_params(labelsize=8.4);ax.set_title(NAMES[p],fontsize=10.4,loc='left',pad=2);ax.grid(axis='y',lw=.6,color='#dce3e8')
    fig.supxlabel('Bước huấn luyện (triệu)',fontsize=10);fig.supylabel('Bản đồ đạt (%)',fontsize=10);fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=4,fontsize=8.4,frameon=False);save(fig,9)
    fig,ax=plt.subplots(figsize=(6.3,3.94),layout='constrained')
    x=np.arange(4);ds=[40,40,40,120]
    for i,p in enumerate(P[2:]):
        v=[k(p,STEPS[-1],20,s) for s in [*SEEDS,None]];bars=ax.bar(x+(.17 if i else -.17),100*np.array(v)/ds,.32,color=colors[i+2],label=NAMES[p])
        ax.bar_label(bars,labels=[f'{n}/{d}' for n,d in zip(v,ds)],fontsize=8.5,padding=2)
    ax.set(xticks=x,xticklabels=['Seed 42','Seed 1042','Seed 2042','Gộp 3 seed'],ylim=(0,100),ylabel='Bản đồ đạt (%)');fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncols=2,frameon=False,fontsize=10);save(fig,10)
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.85),layout='constrained',sharey=True)
    for b,ax in zip((20,100),axes):
        keys=[P[2],P[1],P[0]];counts=[k(p,STEPS[-1],b) for p in keys];names=[NAMES[p] for p in keys];cl=[colors[2],colors[1],colors[0]]
        if b==100:counts.append(max(k(p,0,b) for p in P[:3]));names.append('Ngẫu nhiên¹');cl.append('#808b91')
        bars=ax.bar(range(len(counts)),[n*100/120 for n in counts],color=cl,width=.62)
        ax.bar_label(bars,labels=[f'{v}/120' for v in counts],fontsize=9.7,padding=2)
        ax.set(xticks=range(len(names)),xticklabels=names,ylim=(0,112),yticks=[0,25,50,75,100]);ax.tick_params(axis='x',labelsize=8.9)
        ax.set_title(f'Giới hạn sửa ô {b}%',fontsize=12);ax.grid(axis='y',color='#e0e4e9',lw=.6);ax.set_axisbelow(True)
    fig.supylabel('Bản đồ đạt (%)',fontsize=10.4);save(fig,12)
    nb=json.loads((ROOT/'Binary-PCGRL.ipynb').read_text('utf8'))
    png=next(o['data']['image/png'] for o in nb['cells'][16]['outputs'] if 'image/png' in o.get('data',{}))
    reward=Image.open(io.BytesIO(base64.b64decode(png))).convert('RGB')
    # Preserve the native aspect ratio inside the existing slide picture.
    canvas=Image.new('RGB',(1920,1140),'white');reward.thumbnail((1920,1140))
    factor=min(canvas.width/reward.width,canvas.height/reward.height);im=reward.resize((round(reward.width*factor),round(reward.height*factor)),Image.Resampling.LANCZOS)
    canvas.paste(im,((canvas.width-im.width)//2,(canvas.height-im.height)//2));canvas.save(out/'image13.png')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('destination',type=Path);draw(parser.parse_args().destination)

