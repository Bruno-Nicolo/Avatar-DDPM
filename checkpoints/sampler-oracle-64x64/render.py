"""Render every frozen learned/oracle pair beside the shared training target."""
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from avatar_diffusion.evaluate_shape_visual import _image

root=Path(__file__).resolve().parent
source=torch.load(root.parent/'unconditional-64x64-single-step2000/diagnostic.pt',weights_only=True,map_location='cpu')
oracle=torch.load(root/'samples.pt',weights_only=True,map_location='cpu')
sheet=Image.new('RGB',(8*104,144+4*120),'white')
draw=ImageDraw.Draw(sheet)
sheet.paste(_image(source['target']),(4,4))
draw.text((4,102),'training target',fill='black')
for seed in range(16):
    x,y=(seed%4)*208,144+(seed//4)*120
    for offset,(label,sample) in enumerate((('learned',source['finals'][seed]),('ideal',oracle[seed]))):
        sheet.paste(_image(sample),(x+offset*104+4,y))
        draw.text((x+offset*104+4,y+98),f's{seed} {label}',fill='black')
sheet.save(root/'comparison.png')
