"""Plot the matched one-action and full-session COG-010 measurements."""

import json
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    here = Path(__file__).resolve().parent
    study = here.parent
    receipt = json.loads((study/'RECEIPT_RESULTS.json').read_text())
    panel = sorted((r for r in receipt if r['model']=='cog_original' and r['condition']=='own_store'),
                   key=lambda r:r['delay'])
    sessions = json.loads((study/'session_readout/PAIRED_AUDIT.json').read_text())
    colors = ('#2c5166','#b04b2b')
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.8,4.7),layout='constrained')
    for col,label,color,marker in [('original_accepted','Learned choice',colors[0],'o'),
                                   ('receipt_rule_accepted','Public receipt rule',colors[1],'s')]:
        ax.plot(range(len(panel)),[r[col] for r in panel],marker=marker,label=label,
                color=color,linewidth=2.3,markersize=6)
    ax.set_title('One ready action, original COG',loc='left',fontweight='bold')
    ax.set_ylabel('Accepted starts out of 96')
    ax.set_xlabel('Distractors after the corrected goal')
    ax.set_xticks(range(len(panel)),[f"{r['delay']:,}" for r in panel]); ax.set_ylim(0,103)
    ax.legend(frameon=False,loc='center left')
    pairs = [('Original COG','cog_original'),('Revised COG','cog_balanced'),
             ('Original GRU','gru_original'),('Revised GRU','gru_balanced')]
    for i,(_,model) in enumerate(pairs):
        metric = sessions[model]['pooled']['scope_errors']
        for k,x,y in [('native',i-.18,colors[0]),('receipt_match',i+.18,colors[1])]:
            v=metric[k]; bx.bar(x,v,width=.32,color=y); bx.text(x,v+12,str(v),ha='center',fontsize=9)
    bx.set_title('All actions in 64 full sessions',loc='left',fontweight='bold')
    bx.set_ylabel('Wrong-scope attempts'); bx.set_ylim(0,750)
    bx.set_xticks(range(4),[label.replace(' ','\n') for label,_ in pairs]);
    for a in (ax,bx):
        a.spines[['top','right']].set_visible(False);a.yaxis.grid(True,alpha=.16);a.set_axisbelow(True)
    fig.suptitle('Using the retrieved scope changes what the controller does',fontsize=16,fontweight='bold')
    fig.savefig(here/'COG_010_Receipt_and_Action.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
