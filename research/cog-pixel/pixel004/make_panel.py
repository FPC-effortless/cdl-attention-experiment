"""Visualize fixed first five-group entries of 1001 unseen panel."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('--source',required=True);a=p.parse_args();source=Path(a.source);d=np.load(source/'procedural.npz');caps=json.loads((source/'captions.json').read_text());ctl=np.load('controls_b/1001-192-2.npz');ids=ctl['ids'];sel=range(0,30,5);rows=[('Target',ctl['target']),('Unconditional control',ctl['occupancy']),('Native COG + spatial',np.load('runs_b/HHconv-1001/192/2.npz')['occupancy']),('Unified hybrid + spatial',np.load('runs_b/UAconv-1001/192/2.npz')['occupancy']),('GQA',np.load('runs_b/A0-1001/192/2.npz')['occupancy']),('GRU',np.load('runs_b/GRU-1001/192/2.npz')['occupancy']),('Privileged recolour retrieval',ctl['structured'])];size=100;left=235;w=left+6*size+12;h=72+len(rows)*size+44;im=Image.new('RGB',(w,h),'#f7f8fa');draw=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12);large=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20);draw.text((15,14),'PIXEL-004B | unseen pairs, fixed seed 1001',font=large,fill='#172a3c');draw.text((15,41),'First rendering per held-out object/hue pair; 192 updates; occupancy-first decoding',font=small,fill='#374b5c');palette=d['palette'];checker=np.indices((16,16)).sum(0)%2
for c,i in enumerate(sel):
 title=caps[ids[i]].split(',')[0];draw.text((left+c*size+3,59),title,font=small,fill='#172a3c')
for j,(name,arr) in enumerate(rows):
 y=80+j*size;draw.text((15,y+33),name,font=font,fill='#172a3c')
 for c,i in enumerate(sel):
  arr_i=arr[i];rgb=palette[arr_i].copy();bg=np.where(checker[...,None],222,238).astype(np.uint8);rgb=np.where((arr_i==0)[...,None],bg,rgb);pix=Image.fromarray(rgb).resize((88,88),Image.Resampling.NEAREST);im.paste(pix,(left+c*size,y))
draw.text((15,h-26),'Actual saved predictions. Not artist-quality data. Retrieval control uses parsed attributes and palette rule.',font=small,fill='#374b5c');im.save('panel.png')
