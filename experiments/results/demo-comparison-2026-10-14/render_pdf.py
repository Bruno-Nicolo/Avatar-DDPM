import json
from html import escape
from pathlib import Path

from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parents[3]
source=ROOT/'experiments/results/demo-comparison-2026-10-14'
report=json.loads((source/'comparison.json').read_text())
output=ROOT/'output/pdf/confronto-demo-vecchia-nuova.pdf';output.parent.mkdir(parents=True,exist_ok=True)
width,height=A4
pdf=canvas.Canvas(str(output),pagesize=A4,pageCompression=1)
pdf.setTitle('Confronto delle demo - prompt e immagini')
pdf.setAuthor('DL_project')
body=ParagraphStyle('prompt',fontName='Helvetica',fontSize=10,leading=14,textColor=HexColor('#142330'))
navy=HexColor('#142330');gray=HexColor('#536273');teal=HexColor('#087E8B')
category={'brevi':'PROMPT BREVI','lunghi':'PROMPT COMPLETI','riordinati':'ATTRIBUTI RIORDINATI','fuori_vocab':'PAROLE FUORI VOCABOLARIO'}
centers=(width*.25,width*.75)
for page,case in enumerate(report['cases'],1):
    pdf.setFillColor(teal);pdf.setFont('Helvetica-Bold',9)
    pdf.drawString(36,806,'DL_PROJECT / CONFRONTO DEMO')
    pdf.drawRightString(width-36,806,f'{page:02d} / {len(report["cases"]):02d}')
    pdf.setFillColor(navy);pdf.setFont('Helvetica-Bold',18)
    pdf.drawString(36,777,f'{case["id"]} - {category[case["category"]]}')
    pdf.setFillColor(gray);pdf.setFont('Helvetica',10)
    title=case['title'].replace('all inizio','per primi')
    pdf.drawString(36,757,title)
    note=case['note'].replace('dell utente',"dell'utente").replace('resto e identico','resto è identico')
    note_para=Paragraph(escape(note),ParagraphStyle('note',fontName='Helvetica',fontSize=9,leading=11,textColor=gray))
    _,nh=note_para.wrap(width-72,26)
    assert nh<=26
    note_para.drawOn(pdf,36,739-nh)
    box_top=707;box_height=100
    pdf.setFillColor(HexColor('#F1F5F8'));pdf.roundRect(36,box_top-box_height,width-72,box_height,6,fill=1,stroke=0)
    paragraph=Paragraph(escape(case['prompt']),body)
    _,ph=paragraph.wrap(width-96,box_height-20)
    assert ph<=box_height-20,(case['id'],ph)
    paragraph.drawOn(pdf,48,box_top-12-ph)
    old,new=(case['tokenization'][name] for name in ('old','new'))
    pdf.setFillColor(gray);pdf.setFont('Helvetica',8.5)
    pdf.drawString(36,593,f'Token, inclusi BOS/EOS: vecchio {old["tokens"]}/{old["capacity"]} | nuovo {new["tokens"]}/{new["capacity"]}')
    for y,label,entry in ((579,'Vecchio',old),(566,'Nuovo',new)):
        words=', '.join(entry['unknown_words']) or 'nessuna'
        pdf.drawString(36,y,f'Parole fuori vocabolario - {label}: {words}')
    for center,label,subtitle in zip(centers,('VECCHIO','NUOVO'),('Descrizioni originali / 135 token','Descrizioni corrette / 129 token')):
        pdf.setFillColor(navy);pdf.setFont('Helvetica-Bold',11);pdf.drawCentredString(center,543,label)
        pdf.setFillColor(gray);pdf.setFont('Helvetica',8);pdf.drawCentredString(center,530,subtitle)
    pdf.setStrokeColor(HexColor('#DCE5EB'));pdf.line(width/2,133,width/2,505)
    for seed,label_y,image_y in ((42,513,345),(7,306,138)):
        pdf.setFillColor(teal);pdf.setFont('Helvetica-Bold',9);pdf.drawCentredString(width/2,label_y,f'SEED {seed}')
        for center,name in zip(centers,('old','new')):
            path=source/case['images'][str(seed)][name]
            enlarged=Image.open(path).convert('RGB').resize((384,384),Image.Resampling.NEAREST)
            pdf.drawImage(ImageReader(enlarged),center-80,image_y,width=160,height=160)
    pdf.setFillColor(gray);pdf.setFont('Helvetica',8)
    pdf.drawString(36,108,'Stesso testo e stesso seed per ogni coppia. Output 32x32, ingrandito senza smoothing.')
    pdf.drawString(36,96,'Le parole fuori vocabolario sono convertite in <unk>: il modello non riceve la loro identità.')
    pdf.setStrokeColor(HexColor('#DCE5EB'));pdf.line(36,83,width-36,83)
    pdf.setFont('Helvetica',7)
    for y,label,name in ((68,'Vecchio','old'),(55,'Nuovo','new')):
        model=report['models'][name];folder=Path(model['checkpoint']).parent.name
        pdf.drawString(36,y,f'{label}: {folder} | SHA256 {model["sha256"][:12]}')
    pdf.drawString(36,37,'Entrambi: 512 immagini e 32.000 aggiornamenti. Queste pagine sono un confronto visivo, non una classifica.')
    pdf.showPage()
pdf.save()
print(output)
