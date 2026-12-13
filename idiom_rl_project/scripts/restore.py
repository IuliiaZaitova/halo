"""Rehydrate the exact training/eval data from a released dataset repository."""
import hashlib,sys
from pathlib import Path
from huggingface_hub import hf_hub_download
def restore(repo):
    for line in Path('splits.sha256').read_text().splitlines():
        sha,name=line.split()
        p=Path(name)
        if not p.exists():
            source=Path(hf_hub_download(repo,p.name,repo_type='dataset'))
            if hashlib.sha256(source.read_bytes()).hexdigest()!=sha:
                raise ValueError(f'Unexpected downloaded data: {name}')
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(source.read_bytes())
        if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            raise ValueError(f'Local data changed: {name}')
if __name__=='__main__':restore(sys.argv[1])
