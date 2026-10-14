from pathlib import Path
import json,torch
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parents[2];out=root/'checkpoints/conditional-corrected-labels-1024-32x32-step32000';base=root/'checkpoints/conditional-corrected-labels-512-32x32-step32000'
a=torch.load(base/'conditioning-samples.pt',weights_only=True);b=torch.load(out/'conditioning/samples.pt',weights_only=True);rows=json.loads((out/'conditioning/metrics.json').read_text())['rows'];dest=out/'preservation-review';dest.mkdir(exist_ok=True)
indices=[i for i,r in enumerate(rows) if r['seed'] in (0,1)]
for start in range(0,len(indices),4):
 sheet=Image.new('RGB',(864,4*174),'white');draw=ImageDraw.Draw(sheet)
 for j,i in enumerate(indices[start:start+4]):
  y=j*174;r=rows[i];draw.text((4,y),f"Case {i} seed{r['seed']} color{r['requested']['face_color']}->{r['edited_color']} shape{r['requested']['face_shape']}->{r['edited_shape']}",fill='black')
  for col,(name,tensor) in enumerate((('512 baseline',a),('1024 candidate',b))):
   draw.text((col*432+4,y+18),name+' original / color / shape',fill='black')
   for k,offset in enumerate((0,2,3)):
    p=((tensor[4*i+offset]+1)*127.5).round().byte().permute(1,2,0).numpy();sheet.paste(Image.fromarray(p).resize((128,128),Image.Resampling.NEAREST),(col*432+4+k*140,y+36))
 sheet.save(dest/f'sheet-{start//4+1:02d}.png')
(dest/'cases.json').write_text(json.dumps([dict(index=i,**rows[i]) for i in indices],indent=2)+'\n')
