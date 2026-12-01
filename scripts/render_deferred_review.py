"""Render saved synthetic trajectories/support only; no models or dataset IO."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(root,output):
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError(output)
    modes=['single_candidate','multi_early','multi_late_shared']
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for col,mode in enumerate(modes):
        with np.load(root/('analytic_'+mode+'_trace.npz'),allow_pickle=False) as z:
            a={k:z[k] for k in z.files}
        q=5;ax=axes[0,col];colors=['tab:red','tab:blue','tab:green','tab:orange']
        source=a['source_xy'][0,q]
        for k,color in enumerate(colors):
            coarse=a['candidate_xy_coarse'][0,q,k]
            ax.scatter(*coarse,facecolors='none',edgecolors=color,label='candidate ID '+str(a['candidate_id'][0,q,k]))
            previous=coarse
            for stage,marker in [('128','^'),('256','*')]:
                if not a[stage+'_refined_valid'][0,q,k]:continue
                point=a[stage+'_refined_xy'][0,q,k]
                ax.annotate('',xy=point,xytext=previous,arrowprops=dict(arrowstyle='->',color=color))
                ax.scatter(*point,c=color,marker=marker,s=55);previous=point
        truth=source+np.array([4.,0.]);ax.scatter(*truth,marker='+',c='black',s=100,label='synthetic truth (offline)')
        ax.set(xlim=(source[0]-30,source[0]+35),ylim=(source[1]+35,source[1]-30),xlabel='original x (px)',ylabel='original y (px)',
            title=mode+'\nselected hypothesis '+str(a['selected_hypothesis_id'][0]))
        ax.legend(fontsize=6)
        data=np.stack([a[stage+'_unique_source_support'][0] for stage in ['coarse','128','256']],axis=1)
        ax=axes[1,col];ax.imshow(data,vmin=0,vmax=len(a['source_xy'][0]),cmap='Blues',aspect='auto')
        for h in range(4):
            for stage in range(3):ax.text(stage,h,str(data[h,stage]),ha='center',va='center',color='red')
        ax.set_xticks(range(3),['coarse','128','256']);ax.set_yticks(range(4),[f'slot {i}, ID {v}' for i,v in enumerate(a['hypothesis_id'][0])])
        ax.set(title='Unique supporting source points',xlabel='stage',ylabel='unchanged hypothesis slots')
    fig.suptitle('Synthetic workflow only: coarse circles, 128 triangles, 256 stars; not real-image performance',fontsize=12)
    fig.tight_layout();output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--traces',required=True);p.add_argument('--output',required=True);a=p.parse_args();render(a.traces,a.output)
