# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["modal==1.7.0"]
# ///
"""Paired general capability diagnostic. uv run retention.py or python retention.py --local in Halo vLLM."""
from pathlib import Path
import json, random, re, subprocess, sys


IMAGE = 'public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0'
MODELS = ['Qwen/Qwen3-4B-Instruct-2507','izaitova/Qwen3-4B-Instruct-2507-idiom-grpo']
TOOLS = [{'type':'function','function':{'name':name,'description':desc,'parameters':{
    'type':'object','properties':{arg:{'type':'string'}},'required':[arg],'additionalProperties':False}}}
    for name,desc,arg in [('weather','Current weather in a city','city'),('stock','Inventory by product code','sku'),
                          ('train','Next train by station','station'),('order','Track a delivery by order ID','id')]]

def cases():
    rng=random.Random(137)
    facts=[
        ('Which planet has the Great Red Spot?','Jupiter','Venus','Neptune','Mars'),
        ('What is the chemical symbol for silver?','Ag','Si','Au','Al'),
        ('Which city is the capital of Canada?','Ottawa','Toronto','Vancouver','Montreal'),
        ('Which organ secretes insulin?','Pancreas','Kidney','Liver','Spleen'),
        ('Which element has atomic number 6?','Carbon','Oxygen','Boron','Nitrogen'),
        ('Who wrote Middlemarch?','George Eliot','Jane Austen','Emily Brontë','Mary Shelley'),
        ('Which ocean is largest by area?','Pacific','Indian','Arctic','Atlantic'),
        ('Who painted Guernica?','Picasso','Dalí','Miró','Goya'),
        ('Which city hosted the first modern Olympics?','Athens','London','Paris','Rome'),
        ('What is the SI unit of electrical resistance?','ohm','volt','ampere','farad'),
        ('The Mekong empties into which sea?','South China Sea','Black Sea','Arabian Sea','Red Sea'),
        ('What is the largest moon of Saturn?','Titan','Europa','Ganymede','Triton'),
        ('Which language is Uralic?','Finnish','Swedish','Latvian','Lithuanian'),
        ('Which vitamin is synthesized in skin under UVB light?','D','A','K','C'),
        ('Which gas is most abundant in dry Earth air?','Nitrogen','Oxygen','Argon','Carbon dioxide'),
        ('What instrument measures atmospheric pressure?','Barometer','Hygrometer','Anemometer','Calorimeter'),
        ('Who composed The Magic Flute?','Mozart','Beethoven','Bach','Haydn'),
        ('Which river flows through Baghdad?','Tigris','Nile','Indus','Danube'),
        ('Who discovered penicillin in 1928?','Fleming','Pasteur','Koch','Lister'),
        ('Which empire built Machu Picchu?','Inca','Aztec','Maya','Roman'),
        ('Which sorting algorithm has worst-case time O(n log n)?','Merge sort','Insertion sort','Bubble sort','Selection sort'),
        ('Which author created Hercule Poirot?','Agatha Christie','Arthur Conan Doyle','Raymond Chandler','Dorothy Sayers'),
        ('What is the currency of South Korea?','Won','Yen','Yuan','Baht'),
        ('Which country has the city of Valparaíso?','Chile','Argentina','Peru','Brazil'),
        ('Which cell structure synthesizes proteins from mRNA?','Ribosome','Lysosome','Centriole','Vacuole')]
    for q,*opts in facts:
        answer=opts[0]; rng.shuffle(opts)
        yield 'knowledge',q+' '+' '.join(f'{c}) {v}' for c,v in zip('ABCD',opts))+' Reply with only the option letter.','ABCD'[opts.index(answer)]
    for i in range(25):
        a,b,c=rng.randrange(12,61),rng.randrange(3,10),rng.randrange(2,12)
        question,answer=[
            (f'Compute {a} × {b} - {c}.',a*b-c),
            (f'If {b}x + {c} = {a*b+c}, find x.',a),
            (f'What is {5*b}% of {20*a}?',a*b),
            (f'What is the remainder when {a*c} is divided by {b}?',a*c%b),
            (f'A bus leaves at 09:{b:02d} and arrives at 10:{a%60:02d}. How many minutes elapsed?',60+a%60-b)][i%5]
        yield 'math',question+' Output the integer only.',str(answer)
        words=rng.sample('lime birch oak pear plum ash cedar rose fig pine fern moss'.split(),4)
        w=' '.join(words)
        q,target=[
            (f'Reverse the word order of "{w}" and join with / without spaces.','/'.join(words[::-1])),
            (f'From "{w}" give only the second and fourth words in uppercase, separated by one space.',(words[1]+' '+words[3]).upper()),
            (f'Give the first letters of these words as one lowercase string: {w}.',''.join(x[0] for x in words)),
            (f'Sort alphabetically, lowercase, comma-separated without spaces: {w}.',','.join(sorted(words))),
            (f'Remove the third word of "{w}" and join the rest with hyphens.', '-'.join(words[:2]+words[3:]))][i%5]
        yield 'instructions',q+' Output only the result.',target
        city=['Oslo','Paris','Tokyo','Lima','Berlin','Rome','Seoul'][i//4]
        name,arg,value,request=[
            ('weather','city',city,f'Check the current weather in {city}.'),
            ('stock','sku',f'P-{a}{i}',f'Check inventory for SKU P-{a}{i}.'),
            ('train','station',city+' Central',f'Find the next train from {city} Central.'),
            ('order','id',f'X{i}{c}',f'Track order X{i}{c}.')][i%4]
        yield 'tools',request+' Call the appropriate function exactly once. Use the supplied spelling.',{'name':name,'arguments':{arg:value}}
        x,y,z=words[:3]
        q,key=[
            (f'Only one of {x}, {y}, {z} contains a coin. {x} is empty. If {y} is empty, the coin must be in {x}. Which contains it?',y),
            (f'{z} finished before {x}. {y} finished before {z}. Who finished second?',z),
            (f'All {x} are {y}. No {y} are {z}. Which class cannot overlap {x}, out of {y} and {z}?',z),
            (f'{x} holds a key. {y} holds a pen. {z} holds a bag. First {x} swaps items with {z}, then {z} swaps with {y}. Who has the key?',y),
            (f'Three codes are {x}, {y} and {z}. Exactly two are valid. {z} is invalid. Besides {y}, which is valid?',x)][i%5]
        yield 'reasoning',q+' Output only the exact lowercase label.',key
def correct(kind,text,expected):
    text=text.strip()
    if kind=='tools':
        match=re.fullmatch(r'<tool_call>\s*(.*?)\s*</tool_call>',text,re.S)
        try:
            obj=json.loads(match[1] if match else text)
            return obj==expected
        except ValueError:return False
    return text==expected

def generate(model):
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    llm=LLM(model=model,seed=0,max_model_len=2048,gpu_memory_utilization=.85)
    tok=AutoTokenizer.from_pretrained(model)
    prompts=[]
    for kind,q,_ in cases():
        kwargs={'tools':TOOLS} if kind=='tools' else {}
        prompts.append(tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True,**kwargs))
    results=llm.generate(prompts,SamplingParams(temperature=0,max_tokens=128,seed=0))
    outputs=[x.outputs[0].text for x in results]
    Path('retention-'+str(MODELS.index(model))+'.json').write_text(json.dumps(outputs))

def summarize(outputs):
    tasks=list(cases())
    if len(outputs)!=2 or any(len(x)!=len(tasks) for x in outputs):raise ValueError('Missing outputs')
    rows=[]
    for (k,q,a),x,y in zip(tasks,*outputs):
        rows.append(dict(category=k,prompt=q,answer=a,base=x,grpo=y,base_ok=correct(k,x,a),grpo_ok=correct(k,y,a)))
    summary={}
    for k in sorted({r['category'] for r in rows}):
        rr=[r for r in rows if r['category']==k]
        summary[k]=dict(n=len(rr),base=sum(r['base_ok'] for r in rr),grpo=sum(r['grpo_ok'] for r in rr),
                        losses=sum(r['base_ok'] and not r['grpo_ok'] for r in rr),
                        gains=sum(r['grpo_ok'] and not r['base_ok'] for r in rr))
    return dict(models=MODELS,temperature=0,max_tokens=128,seed=0,summary=summary,items=rows)

def local():
    import tempfile
    script=Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as work:
        outputs=[]
        for i,m in enumerate(MODELS):
            subprocess.run([sys.executable,str(script),'--generate',m],cwd=work,check=True)
            outputs.append(json.loads((Path(work)/f'retention-{i}.json').read_text()))
    return summarize(outputs)

def remote():
    import modal
    image=modal.Image.from_registry(IMAGE).entrypoint([]).add_local_file(Path(__file__).resolve(),'/root/retention.py',copy=True)
    with modal.enable_output():
        app=modal.App.lookup('halo-idiom-retention',create_if_missing=True)
        box=modal.Sandbox.create('/bin/sh','-c','exec python3 -u /root/retention.py --worker 2>&1',
            app=app,image=image,gpu='H100',timeout=1200,env={'HF_HUB_DISABLE_IMPLICIT_TOKEN':'1',
            'VLLM_WORKER_MULTIPROC_METHOD':'spawn','HF_HUB_DISABLE_PROGRESS_BARS':'1'})
        chunks=[]
        try:
            for chunk in box.stdout:
                chunks.append(chunk)
                if 'RETENTION_DATA=' not in chunk:print(chunk,end='',flush=True)
            box.wait()
        finally:
            if box.returncode is None:box.terminate()
    if box.returncode!=0:raise SystemExit('GPU diagnostic failed. See log above.')
    return json.loads(''.join(chunks).rsplit('RETENTION_DATA=',1)[1].splitlines()[0])

if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--worker']:print('RETENTION_DATA='+json.dumps(local()))
    elif args[:1]==['--generate']:generate(args[1])
    elif args in ([],['--local']):
        report=local() if args else remote()
        Path('retention-results.json').write_text(json.dumps(report,indent=2)+'\n')
        print('RETENTION_RESULT='+json.dumps(report['summary']))
    else:raise SystemExit('Run uv run retention.py or python retention.py --local')
