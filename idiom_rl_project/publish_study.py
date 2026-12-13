# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub==2.7.0"]
# ///
"""Update only the Space writeup, explorer and SVG. Reuse its existing blinded examples."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re, subprocess, tempfile, shutil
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
    md=(ROOT/'README.md').read_text().replace('](evidence/gpu-verification.json)','](https://github.com/IuliiaZaitova/halo/blob/work/idiom_rl_project/evidence/gpu-verification.json)').replace('](evidence/error-paths.svg)','](error-paths.svg)')
    front,_=split_card(old['README.md'])
    return {'README.md':(front+md).encode(),'index.html':index.encode(),'error-paths.svg':(ROOT/'evidence/error-paths.svg').read_bytes()}

def split_card(raw):
    text=raw.decode('utf-8-sig').replace('\r\n','\n')
    match=re.match(r'\A---[ \t]*\n.*?\n---[ \t]*\n\s*',text,re.S)
    if not match:
        raise SystemExit('Missing Space metadata. No changes written.')
    front=text[:match.end()]
    if re.search(r'(?m)^app_file:',front) and not re.search(r"""(?m)^app_file:\s*["']?(?:\./)?index\.html["']?\s*$""",front):
        raise SystemExit('Space uses a different entry page. No changes written.')
    return front,text[match.end():]

def merge(name,current,new):
    # The original release folder is normally next to the halo-final clone.
    for folder in (ROOT.parents[1]/'space', ROOT/'space'):
        base=folder/name
        if not base.is_file() or hashlib.sha256(base.read_bytes()).hexdigest()!=ORIGINAL[name]:
            continue
        if not shutil.which('git'):break
        with tempfile.TemporaryDirectory() as tmp:
            a,b,c=[Path(tmp)/v for v in ['live','original','study']]
            for dest,raw in [(a,current),(b,base.read_bytes()),(c,new)]:
                dest.write_bytes(raw.replace(b'\r\n',b'\n'))
            run=subprocess.run(['git','merge-file','-p',str(a),str(b),str(c)],capture_output=True)
            if run.returncode==0:return run.stdout
    return None

def plan(old):
    desired=build(old)
    planned={}
    for name in ['README.md','index.html']:
        current=old[name]
        new=desired[name]
        if current==new:continue
        sha=hashlib.sha256(current.replace(b'\r\n',b'\n')).hexdigest()
        if sha==ORIGINAL[name]:
            planned[name]=new
            continue
        print(name,'differs from the original upload.')
        if name=='README.md':
            front,body=split_card(current)
            if hashlib.sha256(body.strip().encode()).hexdigest()=='791e980e6c18b58ae07f7426b613b5affad1948e91308846cadac54f6d128745':
                planned[name]=new
                continue
        merged=merge(name,current,new)
        if merged is not None:
            print('Preserving non-overlapping edits in',name)
            planned[name]=merged
            continue
        if name=='README.md':
            if '## Why train on meaning?' not in body and '<!-- halo-study-v2 -->' not in body:
                section=new.decode().split('## Why train on meaning?',1)[1].split('## Error breakdown across training conditions',1)[0]
                planned[name]=current+b'\n\n<!-- halo-study-v2 -->\n## Why train on meaning?'+section.encode()
                print('Keeping the existing card and appending the new study section.')
        else:
            page='halo-study-v2.html'
            if page in old and old[page]!=new:
                raise SystemExit('Separate study page has edits. No changes written.')
            planned[page]=new
            if b'<!-- halo-study-v2 -->' not in current:
                if current.count(b'<main>')!=1:
                    raise SystemExit('Different page layout. No changes written.')
                link=b'<!-- halo-study-v2 --><p style="padding:14px;background:#d4e9e4"><a href="halo-study-v2.html">Explore matched translation errors and read the full study &rarr;</a></p>'
                planned[name]=current.replace(b'<main>',b'<main>'+link,1)
                print('Keeping the existing homepage and linking a separate study page.')
    svg='error-paths.svg'
    if svg in old and old[svg]!=desired[svg]:
        raise SystemExit('Existing chart has edits. No changes written.')
    planned[svg]=desired[svg]
    return {k:v for k,v in planned.items() if old.get(k)!=v}

def main():
    api=HfApi()
    if api.whoami()['name'].lower()!='izaitova':raise SystemExit('Sign in as izaitova')
    opts=dict(repo_id=REPO,repo_type='space')
    info=api.repo_info(**opts)
    def read(rev,name):
        return Path(hf_hub_download(**opts,revision=rev,filename=name)).read_bytes()
    old={x.rfilename:read(info.sha,x.rfilename) for x in info.siblings if x.rfilename in [*ORIGINAL,'error-paths.svg','halo-study-v2.html']}
    files=plan(old)
    if not files:
        print('Study already up to date.');return
    print('Updating',', '.join(files),'on top of',info.sha)
    if datetime.now(timezone.utc)>=datetime(2026,12,14,7,59,tzinfo=timezone.utc):
        raise SystemExit('Halo cutoff reached. No changes written.')
    result=api.create_commit(**opts,parent_commit=info.sha,commit_message='Explain training choices and explore matched idiom errors',
                             operations=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=v) for k,v in files.items()])
    for k,v in files.items():
        if read(result.oid,k)!=v:raise RuntimeError('Check upload of '+k)
    print('Updated and verified',result.commit_url)
if __name__=='__main__':main()
