import json
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from avatar_diffusion.data import load_normalized_image

bundle=Path('checkpoints/decoder-attention-512-32x32-step18000')
root=Path(__file__).resolve().parent
root.mkdir(parents=True,exist_ok=True)
control=bundle/'control/conditioning'
candidate=bundle/'conditioning'
left=json.loads((control/'metrics.json').read_text())['rows']
right=json.loads((candidate/'metrics.json').read_text())['rows']
a=torch.load(control/'samples.pt',weights_only=True)
b=torch.load(candidate/'samples.pt',weights_only=True)
assert [(r['image'],r['seed'],r['captions']) for r in left]==[(r['image'],r['seed'],r['captions']) for r in right]
selected=[i for i,r in enumerate(left) if r['seed'] in (0,1)]
assert len(selected)==32

def sheets(kind,sequences):
    for page in range(4):
        sheet=Image.new('RGB',(700,1012),'white');draw=ImageDraw.Draw(sheet)
        draw.text((2,2),'Real | ctrl original / color / shape | new original / color / shape' if kind=='edits'
                  else 'Real | ctrl original / reverse / shuffle | new original / reverse / shuffle',fill='black')
        for row,index in enumerate(selected[page*8:page*8+8]):
            record=left[index]
            for column,tensor in enumerate(sequences(index)):
                pixels=((tensor.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
                sheet.paste(Image.fromarray(pixels).resize((96,96),Image.Resampling.NEAREST),(column*100,20+row*124))
            label = (f"P{index//8} s{record['seed']} color {record['requested']['face_color']}->{record['edited_color']} shape {record['requested']['face_shape']}->{record['edited_shape']}" if kind=='edits' else f"P{index//8} s{record['seed']} color {record['requested']['face_color']} shape {record['requested']['face_shape']}; same attribute values")
            draw.text((2,20+row*124+98),label,fill='black')
        sheet.save(root/f'{kind}-{page+1}.png')

real=lambda i:torch.from_numpy(load_normalized_image(Path('data/raw/cartoonset10k')/left[i]['image']))
sheets('edits',lambda i:[real(i),a[4*i],a[4*i+2],a[4*i+3],b[4*i],b[4*i+2],b[4*i+3]])
if (bundle/'robustness/metrics.json').exists():
    def orders(folder):
        report=json.loads((folder/'metrics.json').read_text())
        images=torch.load(folder/'samples.pt',weights_only=True)
        return {(r['image'],r['seed'],r['mode']):images[j] for j,r in enumerate(report['rows'])}
    ar=orders(bundle/'control/robustness')
    br=orders(bundle/'robustness')
    def ordered(i):
        key=left[i]['image'],left[i]['seed']
        return [real(i),a[4*i],ar[(*key,'reverse')],ar[(*key,'shuffle')],b[4*i],br[(*key,'reverse')],br[(*key,'shuffle')]]
    sheets('orders',ordered)
(root/'cases.json').write_text(json.dumps([{'prompt_index':i//8,'seed':left[i]['seed'],'image':left[i]['image'],'captions':left[i]['captions']} for i in selected],indent=2)+'\n')
print('Saved complete fixed seed0/1 review sheets.')
