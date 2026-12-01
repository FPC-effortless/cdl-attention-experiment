from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json
x=np.load('procedural.npz');palette=x['palette'];caps=json.load(open('captions.json'));arms=['HH','U','HHconv','UAconv','A0','GRU'];names=['Native HH','Unified U','Native + spatial','Unified + GQA + spatial','GQA','GRU'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',11);head=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17);sub=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
for seed in (1001,1002):
 for k in ('1','2'):
  files=[Path('runs')/f'{a}-{seed}'/f'{k}_generation.npz' for a in arms]
  if not all(f.exists() for f in files):continue
  dat=[np.load(f) for f in files];ids=dat[0]['ids'];assert all(np.array_equal(d['ids'],ids) for d in dat);y=dat[0]['target'];control=np.load(f'controls-{seed}-{k}.npz');assert np.array_equal(control['ids'],ids)
  for mode in ('sample','greedy'):
   rows=[y]+[d[mode] for d in dat]+[control['trigram'],control['structured']];labels=['Target (procedural)']+names+['Caption trigram retrieval','Structured retrieval'];w=158+12*100;hh=104+len(rows)*104
   im=Image.new('RGB',(w,hh),'#f4f5f7');d=ImageDraw.Draw(im);d.text((10,10),f'COG-PIXEL-002 | seed {seed} | '+('known pairs, held-out renders' if k=='1' else 'unseen object-colour pairs')+f' | {mode}',fill='#172332',font=head)
   d.text((10,37),'All 12 fixed generation prompts. Transparent pixels are grey checkerboard. No output post-processing.',fill='#435261',font=sub)
   for j,i in enumerate(ids):
    lines=caps[i].split(', ');d.text((158+j*100,59),'\n'.join(lines[:2]),fill='#172332',font=font)
   for r,(label,pixels) in enumerate(zip(labels,rows)):
    yy=102+r*104;d.text((10,yy+32),label,fill='#172332',font=font)
    for j,a in enumerate(pixels):
     color=palette[a].copy();bg=(np.indices((16,16)).sum(0)%2)*20+205;color[a==0]=np.repeat(bg[...,None],3,-1)[a==0];sprite=Image.fromarray(color.astype('uint8')).resize((96,96),Image.Resampling.NEAREST);im.paste(sprite,(158+j*100,yy))
   im.save(f'panel-{seed}-{k}-{mode}.png')
