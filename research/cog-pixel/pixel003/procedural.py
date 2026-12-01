"""Original procedural corpus, not external pixel art."""
import itertools,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
SHAPES=('sword','potion','shield','key','tree','heart')
COLORS=('red','blue','green','gold','purple','cyan')
RGB=np.array([[0,0,0],*[q for c in [(216,55,66),(56,112,220),(66,169,84),(220,172,53),(152,75,199),(50,178,184)] for q in [tuple(int(v*.52) for v in c),c,tuple(min(255,int(v*.6+102)) for v in c)]]],dtype=np.uint8)
def sprite(s,c,z,x,y,st):
 im=Image.new('L',(12,12));d=ImageDraw.Draw(im);a=c*3+1;b=a+1;h=a+2 if st else b
 if s==0:
  d.polygon([(9,0),(11,0),(11,2),(5,8),(3,6)],fill=b,outline=a);d.line([(9,1),(4,6)],fill=h);d.polygon([(1,5),(6,10),(5,11),(0,6)],fill=a);d.line([(3,8),(1,10)],fill=b,width=2)
 elif s==1:
  d.rounded_rectangle((1,4,10,11),radius=3,fill=b,outline=a);d.rectangle((4,1,7,4),fill=b,outline=a);d.rectangle((3,0,8,1),fill=a);d.line((3,6,3,9),fill=h)
 elif s==2:
  d.polygon([(1,1),(10,1),(10,6),(8,9),(6,11),(5,11),(3,9),(1,6)],fill=b,outline=a);d.line((5,2,5,9),fill=h,width=2)
 elif s==3:
  d.ellipse((0,0,6,6),fill=b,outline=a);d.ellipse((2,2,4,4),fill=0);d.line((5,5,10,10),fill=b,width=3);d.line((9,8,11,6),fill=a,width=2);d.line((10,10,11,9),fill=a,width=2);d.point((1,3),fill=h)
 elif s==4:
  d.rectangle((5,7,6,11),fill=a);d.polygon([(5,0),(1,5),(3,5),(0,9),(11,9),(8,5),(10,5),(6,0)],fill=b,outline=a);d.line((5,2,3,5),fill=h)
 else:
  d.polygon([(0,3),(2,1),(4,1),(6,3),(8,1),(10,1),(11,3),(11,6),(6,11),(5,11),(0,6)],fill=b,outline=a);d.line((2,3,2,5),fill=h)
 im=im.resize((z,z),Image.Resampling.NEAREST);out=Image.new('L',(16,16));out.paste(im,((16-z)//2+x,(16-z)//2+y));return np.array(out,dtype=np.uint8)
def build():
 rows=[];ids=[];seen=set();splits=[];caps=[];attrs=[]
 for s,c,z,x,y,st in itertools.product(range(6),range(6),(8,10,12),(-1,0,1),(-1,0,1),(0,1)):
  im=sprite(s,c,z,x,y,st);h=hashlib.sha256(im.tobytes()).hexdigest()
  if h in seen:continue
  seen.add(h);cap=f'{COLORS[c]} {SHAPES[s]}, {dict(zip((8,10,12),("small","medium","large")))[z]}, {("left","center","right")[x+1]} {("top","middle","bottom")[y+1]}, {("flat","shaded")[st]}'
  split=2 if (c-s)%6==0 else int(int(h[:8],16)%8==0)
  rows.append(im);ids.append(h);splits.append(split);caps.append(cap);attrs.append([s,c,z,x,y,st])
 np.savez_compressed('procedural.npz',pixels=np.stack(rows),split=np.array(splits),attrs=np.array(attrs),palette=RGB);Path('captions.json').write_text(json.dumps(caps));Path('image_hashes.json').write_text(json.dumps(ids));print('dataset',len(rows),np.bincount(splits).tolist(),flush=True)
if __name__=='__main__':build()
