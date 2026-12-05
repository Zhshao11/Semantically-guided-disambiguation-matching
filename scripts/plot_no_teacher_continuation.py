"""Static curves from delivered CSV only; no training/runtime imports."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root)
    with (root/'learning_curves.csv').open() as f:rows=list(csv.DictReader(f))
    colors=dict(B0='#2865a8',B1='#d97b0b',B2='#268256',B3='#ad4d83')
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    selected_labels={}
    for method,color in colors.items():
        r=[x for x in rows if x['method']==method]
        epoch=[int(x['epoch']) for x in r]
        axes[0].plot(epoch,[float(x['train_loss']) for x in r],'-o',color=color,label=method,lw=2,ms=5)
        axes[1].plot(epoch,[float(x['SR5_percent']) for x in r],'-o',color=color,label=method,lw=2,ms=5)
        selected=[x for x in r if x['selected']=='True']
        assert len(selected)==1
        axes[1].scatter([int(selected[0]['epoch'])],[float(selected[0]['SR5_percent'])],marker='*',s=190,
                        color=color,edgecolor='black',linewidth=.7,zorder=4)
        key=(int(selected[0]['epoch']),float(selected[0]['SR5_percent']))
        selected_labels.setdefault(key,[]).append(method)
    for (epoch,value),methods in selected_labels.items():
        axes[1].annotate('/'.join(methods),xy=(epoch,value),xytext=(-9,9),
                         textcoords='offset points',ha='right',fontsize=8)
    for ax in axes:
        ax.axvline(2.5,ls='--',color='#888888',lw=1)
        ax.set_xticks([1,2,3,4]);ax.set_xlabel('Cumulative module epoch');ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Sample-weighted training loss');axes[0].set_ylim(bottom=0)
    axes[0].set_title('Training: 1,500 pairs per epoch')
    axes[1].set_ylabel('SR@5px (%)');axes[1].set_ylim(0,100)
    axes[1].set_title('Validation: 176 fixed pairs, RMSE < 5px')
    axes[1].legend(loc='upper left',frameon=False,ncol=2)
    fig.suptitle('B0-B3 same-run continuation | epochs 3-4 added; stars: selected checkpoint',fontsize=11)
    fig.text(.5,-.035,'Single paired seed. Validation used for selection. Module test not run. Dashed line marks continuation.',ha='center',fontsize=9,color='#555555')
    fig.savefig(root/'learning_curves.png',dpi=220,bbox_inches='tight')
    fig.savefig(root/'learning_curves.svg',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
