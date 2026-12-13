# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub==2.7.0"]
# ///
"""Update only the Space writeup, explorer and SVG. Reuse its existing blinded examples."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd

ROOT=Path(__file__).resolve().parent
REPO='izaitova/halo-idiom-rl'
ORIGINAL={'README.md':'fe6b8feeb2e3e54da5c47077fcf7207fef277ee7e7a3f61a093d666ffb4dc35d',
          'index.html':'bd8a1e6c78221854f22393195aeab686c89f7519d4767edd03d313f019562765'}

def build(old):
    text=old['index.html'].decode()
    start=text.index('const data=')+len('const data=')
    rows,n=json.JSONDecoder().raw_decode(text[start:])
    if len(rows)!=651:raise ValueError('Unexpected explorer sample')
    canonical=json.dumps(rows,ensure_ascii=True,separators=(',',':')).encode()
    if hashlib.sha256(canonical).hexdigest()!='680d7b902e9c5e43de866920bc24785f94dcf8ff76c90b515acfed60de0db010':
        raise SystemExit('The 651 example records have changed. No changes written.')
    template=(ROOT/'scripts/explorer.html').read_text()
    if template.count('DATA_HERE')!=1:raise ValueError('Wrong template version')
    index=template.replace('DATA_HERE',text[start:start+n])
    md=(ROOT/'README.md').read_text()
    for item in ['evidence/math-audit.json','evidence/retention.json','audit_retention.py','evidence/gpu-verification.json','evidence/rewards.csv','scripts/figures.py','retention.py']:
        md=md.replace(']('+item+')','](https://github.com/IuliiaZaitova/halo/blob/work/idiom_rl_project/'+item+')')
    for svg in FIGURES:
        md=md.replace('](evidence/'+svg+')',']('+svg+')')
    md=md.replace('](#reproduction-and-sources)','](https://github.com/IuliiaZaitova/halo/tree/work/idiom_rl_project#reproduction-and-sources)')
    front,_=split_card(old['README.md'])
    return {'README.md':(front+md).encode(),'index.html':index.encode(),
            **{name:(ROOT/'evidence'/name).read_bytes() for name in FIGURES}}

FIGURES=['error-paths.svg','training.svg','rewards.svg']

def split_card(raw):
    text=raw.decode('utf-8-sig').replace('\r\n','\n')
    match=re.match(r'\A---[ \t]*\n.*?\n---[ \t]*\n\s*',text,re.S)
    if not match:
        raise SystemExit('Missing Space metadata. No changes written.')
    front=text[:match.end()]
    if re.search(r'(?m)^app_file:',front) and not re.search(r"""(?m)^app_file:\s*["']?(?:\./)?index\.html["']?\s*$""",front):
        raise SystemExit('Space uses a different entry page. No changes written.')
    return front,text[match.end():]

def plan(old):
    desired=build(old)
    planned={}
    for name in FIGURES:
        if name in old and old[name]!=desired[name]:
            raise SystemExit('Existing figure differs: '+name+'. No changes written.')
        planned[name]=desired[name]
    if old['README.md']!=desired['README.md']:
        _,body=split_card(old['README.md'])
        if hashlib.sha256(body.strip().encode()).hexdigest() in ['b0c44321202a6a2c8bdba4b2185eb73b4c85e10df81e8fb61a9181c0e4c6032b', '791e980e6c18b58ae07f7426b613b5affad1948e91308846cadac54f6d128745', 'c5a3f4fb3d7ad9b731d44a597b49693dd0d4563e123ee7af45c38c7937e79d34']:
            planned['README.md']=desired['README.md']
        elif '<!-- halo-v3 -->' not in body:
            print('Custom card preserved. Adding a link to the expanded study.')
            planned['README.md']=old['README.md']+b'\n\n<!-- halo-v3 -->\n[Expanded study with error analysis, reward curves and replication guide](https://github.com/IuliiaZaitova/halo/tree/work/idiom_rl_project)\n'
    home=old['index.html']
    if home!=desired['index.html']:
        if hashlib.sha256(home.replace(b'\r\n',b'\n')).hexdigest() in (ORIGINAL['index.html'],'125bb4f3134ea3b6d187b9a38de8e9da95a264cb9599be8b54751f29dedba132','9afa10fc33e36ed98b12910d0fa52759ab38621de95175a26ef47d168182044a'):
            planned['index.html']=desired['index.html']
        else:
            print('Keeping custom homepage and linking the expanded explorer.')
            page='halo-study-v3.html'
            if page in old and old[page]!=desired['index.html'] and hashlib.sha256(old[page]).hexdigest()!='125bb4f3134ea3b6d187b9a38de8e9da95a264cb9599be8b54751f29dedba132':
                raise SystemExit('Edited study page detected. No changes written.')
            planned[page]=desired['index.html']
            if b'<!-- halo-v3 -->' not in home:
                if home.count(b'<main>')!=1:
                    raise SystemExit('Unexpected homepage structure. No changes written.')
                link=b'<!-- halo-v3 --><p style="padding:14px;background:#d4e9e4"><a href="halo-study-v3.html#study">Full study, training diagram and reward curves &rarr;</a></p>'
                planned['index.html']=home.replace(b'<main>',b'<main>'+link,1)
    return {k:v for k,v in planned.items() if old.get(k)!=v}

def main():
    api=HfApi()
    if api.whoami()['name'].lower()!='izaitova':raise SystemExit('Sign in as izaitova')
    opts=dict(repo_id=REPO,repo_type='space')
    info=api.repo_info(**opts)
    def read(rev,name):
        return Path(hf_hub_download(**opts,revision=rev,filename=name)).read_bytes()
    old={x.rfilename:read(info.sha,x.rfilename) for x in info.siblings if x.rfilename in [*ORIGINAL,*FIGURES,'halo-study-v3.html']}
    files=plan(old)
    if not files:
        print('Study already up to date.');return
    print('Updating',', '.join(files),'on top of',info.sha)
    if datetime.now(timezone.utc)>=datetime(2026,12,14,7,59,tzinfo=timezone.utc):
        raise SystemExit('Halo cutoff reached. No changes written.')
    result=api.create_commit(**opts,parent_commit=info.sha,commit_message='Report paired general capability diagnostic and instruction regressions',
                             operations=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=v) for k,v in files.items()])
    for k,v in files.items():
        if read(result.oid,k)!=v:raise RuntimeError('Check upload of '+k)
    print('Updated and verified',result.commit_url)
if __name__=='__main__':main()
