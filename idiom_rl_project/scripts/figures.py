"""Rebuild the two figures from evidence/rewards.csv with the Python standard library."""
import csv
from html import escape
from pathlib import Path
from statistics import mean
OUT=Path(__file__).resolve().parents[1]/'evidence'
ink='#15383b'
def canvas(height,title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" viewBox="0 0 1040 {height}" role="img"><title>{title}</title><rect width="100%" height="100%" fill="#faf8f1" rx="18"/>']
def label(x,y,t,size=19,bold=False,anchor='start',color=ink):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{escape(str(t))}</text>')
def line(x,y,x2,y2,c='#b6c8c0',w=2):
    svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')
def save(name):
    (OUT/name).write_text(''.join(svg)+'</svg>\n')
def box(x,y,w,h,title,lines,fill='#e2ede7'):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}"/>')
    label(x+20,y+33,title,22,True)
    for i,t in enumerate(lines):label(x+20,y+63+i*25,t,18)
def arrow(x,y):
    svg.append(f'<path d="M{x-7} {y-9}h14l-7 10Z" fill="#527674"/>')
svg=canvas(607,'Halo training and reward design')
label(35,47,'How one German sentence becomes a training signal',32,True)
box(35,76,293,110,'1   Supervised tuning',['Qwen3 4B · 2 epochs','1,302 pairs in the SFT file'])
box(373,76,292,110,'2   Merge the adapter',['Shared starting policy','Rank 32 · LoRA α = 64'])
box(710,76,295,110,'3   Sample translations',['8 answers per prompt','1,039 prompts in the RL file'])
for x in [328,665]:
    line(x,131,x+35,131,ink)
    svg.append(f'<path d="M{x+32} 124l10 7-10 7Z" fill="{ink}"/>')
line(858,186,858,211); line(263,211,858,211)
for x in [263,777]:
    line(x,211,x,231);arrow(x,238);line(x,382,x,408)
box(35,238,456,144,'Rule reward  ·  0–1',['Failed checks zero this term only.','Otherwise use character overlap (chrF).','A literal keyword hit halves the score.'],'#f9e3bd')
box(549,238,456,144,'Semantic reward  ·  0–1',['DeepSeek scores against the reference.','Idiom meaning × 2, fidelity × 1, fluency × 0.5.','The rule-only comparison omits this term.'],'#e8dfef')
line(263,408,777,408);line(520,408,520,428);arrow(520,435)
box(181,435,678,106,'4   Add both rewards with equal weight',['Halo Async GRPO updates the policy over 200 steps.','The next prompts use the updated policy.'],'#c9e8dc')
label(520,578,'Evaluation uses separate held-out sentences. Gemma and GPT-OSS supply no training reward.',18,False,'middle')
save('training.svg')
rows=list(csv.DictReader((OUT/'rewards.csv').open()))
assert [int(r['step']) for r in rows]==list(range(1,201))
svg=canvas(515,'GRPO reward trajectories across training seeds')
label(35,45,'Training rewards across three seeds',31,True)
colors=['#007669','#ac510e','#775198']
for i,c in enumerate(colors):
    x=40+150*i;line(x,82,x+32,82,c,4);label(x+42,88,'Seed '+str(13+i),18)
label(1000,88,'Trailing 10-step mean · 200 updates',17,False,'end')
for j,(key,title,lo,hi) in enumerate([('full','Full GRPO',1.0,1.8),('rules','Rule-only GRPO',.4,.8)]):
    x=82+505*j
    label(x,137,title,22,True)
    label(x+400,137,'range 0–2' if j==0 else 'range 0–1',16,False,'end')
    for t in range(5):
        y=170+t*55
        line(x,y,x+400,y,'#cedad4',1)
        label(x-10,y+6,f'{hi-(hi-lo)*t/4:.1f}',16,False,'end')
        label(x+t*100,417,t*50,16,False,'middle')
    for i,c in enumerate(colors):
        a=[float(r[f'{key}_{13+i}']) for r in rows]
        pts=[]
        for k in range(9,200):
            v=mean(a[k-9:k+1])
            assert lo<=v<=hi,(key,v)
            pts.append(f'{x+2*(k+1)},{170+(hi-v)*220/(hi-lo):.1f}')
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{c}" stroke-width="2.4" stroke-linejoin="round"/>')
label(535,453,'Training step',18,True,'middle')
label(520,489,'The panels have different scales. Compare trajectories within a panel. Only full GRPO receives a judge score.',17,False,'middle')
save('rewards.svg')
