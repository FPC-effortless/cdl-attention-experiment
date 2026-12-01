"""Generate and export a native-resolution RGBA sprite from a trained checkpoint."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pixel_model import PixelCOG,caption_ids
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('caption');p.add_argument('output',type=Path);p.add_argument('--seed',type=int,default=1);p.add_argument('--temperature',type=float,default=1.);a=p.parse_args()
r=torch.load(a.run/'model.pt',weights_only=True,map_location='cpu');cfg=r['config'];model=PixelCOG(cfg['arm'],ff=cfg['ff'],traversal=cfg['traversal']);model.load_state_dict(r['state_dict']);model.eval();ids=model.generate(torch.tensor([caption_ids(a.caption)]),a.temperature,torch.Generator().manual_seed(a.seed))[0].numpy();palette=np.load(a.run/'palette.npy',allow_pickle=False);rgb=palette[ids].astype('uint8');rgba=np.concatenate((rgb,((ids!=0)*255).astype('uint8')[...,None]),axis=-1);Image.fromarray(rgba,'RGBA').save(a.output)
