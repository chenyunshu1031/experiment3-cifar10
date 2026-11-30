"""Build print-ready figures from the new artifact tables without loading any model."""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from experiments.followup_shared import output_args


from src.paths import FOLLOWUP as ROOT
COLORS=('#566778','#007A87','#B6502A','#785584')
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'], 'font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})


def csv_rows(experiment,name):
    with (ROOT/experiment/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def save(fig,dest,experiment,name):
    folder=dest/experiment
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/name,dpi=240,facecolor='white');plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True);ax.yaxis.grid(True,color='#E5E8EC',lw=.6)


def e50(dest):
    case=csv_rows('E50','CASES.csv')
    labels={'both_correct':'共同正确','both_wrong':'共同错误','smoothed_corrected':'平滑纠正','smoothed_new_error':'平滑新增错分'}
    zh=dict(zip(('airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck'),('飞机','汽车','鸟','猫','鹿','狗','蛙','马','船','卡车')))
    with np.load(ROOT/'E50'/'cohort_and_curves.npz',allow_pickle=False) as data:
        fig,axs=plt.subplots((len(case)+1)//2,6,figsize=(10.0,8.1),layout='constrained',squeeze=False)
        for ax in axs.flat:ax.set_axis_off()
        for j,r in enumerate(case):
            ii,base=j//2,(j%2)*3
            image=data['case_images'][j]
            for k,key in enumerate(('original','CE','LS')):
                ax=axs[ii,base+k]; ax.imshow(image,interpolation='nearest')
                if key!='original': ax.imshow(data[key+'_case_heat'][j],cmap='magma',vmin=0,vmax=1,alpha=.57,interpolation='bilinear')
                if key=='original':title=f"{r['index']} · 真类{zh[r['truth']]}\n{labels[r['group_e38_fp32']]}"
                else:title=f"{key} · {zh[r[key+'_prediction']]} {float(r[key+'_confidence']):.1%}"
                ax.set_title(title,fontsize=9.8,pad=5)
        bar=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='magma'),ax=axs,location='bottom',shrink=.42,pad=.04,aspect=32)
        bar.set_label('逐图归一化Grad-CAM（原图叠加）')
        save(fig,dest,'E50','GRAD_CAM_CASES.png')
    rows=csv_rows('E50','DELETION_CURVES.csv')
    fig,axes=plt.subplots(2,2,figsize=(8.8,6.1),layout='constrained')
    labels=(('margin','真实类logit分差降幅'),('norm_margin','按干净logit尺度归一化'),('p_true','真实类概率降幅'),('accuracy','正确率降幅'))
    for ax,(key,label) in zip(axes.flat,labels):
        for ai,arm in enumerate(('CE','LS')):
            same=[r for r in rows if r['metric']==key and r['arm']==arm and float(r['coverage'])<=.5]
            for style,m,k in (('-','o','mean_hot'),('--','s','mean_random')):
                ax.plot([100*float(r['coverage']) for r in same],[float(r[k]) for r in same],marker=m,ls=style,ms=3.4,lw=1.2,color=COLORS[ai],label=arm+(' 热区顺序' if k=='mean_hot' else ' 随机顺序'))
        ax.set_title(label,loc='left');ax.set_xlabel('遮挡比例');ax.xaxis.set_major_formatter(PercentFormatter());grid(ax)
        if key in ('p_true','accuracy'):ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0,0].legend(frameon=False,fontsize=8)
    save(fig,dest,'E50','DELETION_CURVES.png')


def e51(dest):
    arms=('A_CE_raw','B_CE_cal','C_LS_raw','D_LS_cal')
    labels=('CE 未校准','CE 温度校准','平滑 未校准','平滑 温度校准')
    rel=csv_rows('E51','RELIABILITY.csv'); risk=csv_rows('E51','RISK_COVERAGE.csv')
    f1,a1=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    f2,a2=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for j,(scope,title) in enumerate((('val_select','选模验证集'),('official_reused','官方测试集（复用）'))):
        ax=a1[j];rx=a2[j];ax.plot([0,1],[0,1],':',color='#9BA4AB',lw=1,label='理想校准')
        for k,(arm,descriptor) in enumerate(zip(arms,labels)):
            q=[r for r in rel if r['split']==scope and r['arm']==arm and r['n_bins']=='15' and int(r['n'])>0]
            x=[float(r['mean_confidence']) for r in q];y=[float(r['accuracy']) for r in q]
            ax.plot(x,y,lw=1.1,ls='-' if k%2==0 else '--',color=COLORS[k],label=descriptor)
            ax.scatter(x,y,s=[5+35*np.sqrt(int(r['n'])/(4000 if j==0 else 10000)) for r in q],color=COLORS[k],alpha=.84)
            q=[r for r in risk if r['split']==scope and r['arm']==arm and float(r['coverage'])>=.5]
            rx.plot([float(r['coverage']) for r in q],[float(r['risk']) for r in q],lw=1.3,ls='-' if k%2==0 else '--',color=COLORS[k],label=descriptor)
        for ae,x,y in [(ax,'平均最高类置信度','分箱内准确率'),(rx,'保留比例','保留样本错误率')]:
            ae.set_title(title,loc='left');ae.set_xlabel(x);ae.set_ylabel(y);ae.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));ae.yaxis.set_major_formatter(PercentFormatter(1));grid(ae)
        ax.set_xlim(.13,1.02);ax.set_ylim(0,1.03);rx.set_xlim(.5,1.005)
    a1[0].legend(loc='upper left',frameon=False,fontsize=8);a2[0].legend(loc='upper left',frameon=False,fontsize=8)
    save(f1,dest,'E51','RELIABILITY.png');save(f2,dest,'E51','RISK_COVERAGE.png')


def e52(dest):
    rows=csv_rows('E52','STRATEGY_LATENCY.csv')
    labels=('单视图','固定门控','全量翻转')
    f,axes=plt.subplots(1,3,figsize=(10.0,3.45),layout='constrained')
    for ax,(key,title) in zip(axes,(('throughput','吞吐（张/秒）'),('median_ms','中位延迟（ms/批）'),('p90_ms','P90（ms/批）'))):
        for k,(rule,label) in enumerate(zip(('single','cal_max','all_flip'),labels)):
            selected=[r for r in rows if r['policy']==rule]; vals=[float(r[key]) for r in selected]
            ax.errorbar(np.arange(3)+(.0+k*.06-.06),vals,yerr=[[v-float(r[key+'_min']) for v,r in zip(vals,selected)],[float(r[key+'_max'])-v for v,r in zip(vals,selected)]],
                        marker='o',lw=1.3,capsize=3,ms=3.7,color=COLORS[k],label=label)
        ax.set_xticks(range(3),['1','16','64']);ax.set_xlabel('批量大小');ax.set_title(title,loc='left');grid(ax)
    axes[0].legend(frameon=False,fontsize=8)
    save(f,dest,'E52','THROUGHPUT_AND_LATENCY.png')
    counts=csv_rows('E52','BY_TRIGGER_COUNT.csv'); raw=[]
    for i in range(1,4):
        for b in (16,64):raw.extend(r for r in csv_rows('E52',f'round{i}_batch{b}_trace.csv') if r['policy']=='cal_max')
    f,axes=plt.subplots(1,2,figsize=(8.8,3.7),layout='constrained')
    for ax,b in zip(axes,('16','64')):
        z=[r for r in raw if r['batch_size']==b]
        ax.scatter([int(r['extra']) for r in z],[float(r['wall_ms']) for r in z],s=11,alpha=.25,color=COLORS[0],label='带打点批次')
        v=[r for r in counts if r['batch_size']==b]
        ax.plot([int(r['triggered']) for r in v],[float(r['wall_median_ms']) for r in v],marker='o',ms=4,color=COLORS[1],label='按触发数的中位数')
        ax.set_title(f'批量{b}',loc='left');ax.set_xlabel('额外翻转样本数');ax.set_ylabel('带打点批次耗时（ms）');grid(ax)
    axes[0].legend(frameon=False,fontsize=8)
    save(f,dest,'E52','TRIGGER_COUNT_VS_LATENCY.png')


if __name__=='__main__':
    dest, _ = output_args('E50–E52 archive plots')
    e50(dest)
    e51(dest)
    e52(dest)
