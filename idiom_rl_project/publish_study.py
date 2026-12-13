# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub==2.7.0"]
# ///
"""Update only the Space writeup, explorer and SVG. Reuse its existing blinded examples."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json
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
    template=(ROOT/'scripts/explorer.html').read_text()
    if template.count('DATA_HERE')!=1:raise ValueError('Wrong template version')
    index=template.replace('DATA_HERE',text[start:start+n])
    md=(ROOT/'README.md').read_text().replace('](evidence/gpu-verification.json)','](https://github.com/IuliiaZaitova/halo/blob/work/idiom_rl_project/evidence/gpu-verification.json)').replace('](evidence/error-paths.svg)','](error-paths.svg)')
    front=old['README.md'].decode().split('# Did it')[0]
    return {'README.md':(front+md).encode(),'index.html':index.encode(),'error-paths.svg':(ROOT/'evidence/error-paths.svg').read_bytes()}

def main():
    api=HfApi()
    if api.whoami()['name'].lower()!='izaitova':raise SystemExit('Sign in as izaitova')
    opts=dict(repo_id=REPO,repo_type='space')
    info=api.repo_info(**opts)
    def read(rev,name):
        return Path(hf_hub_download(**opts,revision=rev,filename=name)).read_bytes()
    old={x.rfilename:read(info.sha,x.rfilename) for x in info.siblings if x.rfilename in [*ORIGINAL,'error-paths.svg']}
    files=build(old)
    if old==files:
        print('Study already up to date.');return
    if {k:hashlib.sha256(v).hexdigest() for k,v in old.items()}!=ORIGINAL:
        raise SystemExit('Space changed since staging. No changes written.')
    if datetime.now(timezone.utc)>=datetime(2026,12,14,7,59,tzinfo=timezone.utc):
        raise SystemExit('Halo cutoff reached. No changes written.')
    result=api.create_commit(**opts,parent_commit=info.sha,commit_message='Explain training choices and explore matched idiom errors',
                             operations=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=v) for k,v in files.items()])
    for k,v in files.items():
        if read(result.oid,k)!=v:raise RuntimeError('Check upload of '+k)
    print('Updated and verified',result.commit_url)
if __name__=='__main__':main()
