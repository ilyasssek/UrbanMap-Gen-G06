import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import torch
from torch.utils.data import Dataset

def pair(p,side):
    im=Image.open(p).convert('RGB'); w,h=im.size
    if w!=2*h: raise ValueError(f'Invalid pair: {p}')
    a,b=im.crop((0,0,h,h)),im.crop((h,0,w,h))
    return (a,b) if side=='left' else (b,a)
def phash(im):
    a=np.array(im.convert('L').resize((32,32)),dtype=np.float32)
    d=cv2.dct(a)[:8,:8].ravel(); bits=d>np.median(d[1:])
    return int(''.join(str(int(v)) for v in bits),2)
def prepare(root,side):
    root=Path(root).resolve(); seen=[]; result={'train':[],'val':[],'test':[]}; rejected=[]
    for folder,target in [('val','test'),('train','train')]:
        for p in sorted((root/folder).glob('*')):
            if not p.is_file(): continue
            try:
                a,b=pair(p,side); h=phash(a); exact=hashlib.sha256(a.tobytes()).hexdigest()
                if any(exact==e or (h^q).bit_count()<=5 for e,q in seen):
                    rejected.append(str(p)); continue
                seen.append((exact,h)); result[target].append(str(p))
            except Exception as e: rejected.append(f'{p}: {e}')
    random.Random(42).shuffle(result['train']); n=max(1,round(len(result['train'])*.1))
    result['val']=result['train'][:n]; result['train']=result['train'][n:]
    if not all(result.values()): raise ValueError('Empty split: verify dataset')
    out=Path('splits.json')
    if out.exists(): raise FileExistsError('splits.json already frozen')
    out.write_text(json.dumps({'side':side,**result},indent=2)); Path('rejected.json').write_text(json.dumps(rejected,indent=2))
    print({k:len(v) for k,v in result.items()})
class Maps(Dataset):
    def __init__(self,split,augment=False):
        d=json.loads(Path('splits.json').read_text()); self.paths=d[split]; self.side=d['side']; self.augment=augment
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        a,b=pair(self.paths[i],self.side)
        if self.augment and random.random()<.5: a,b=[x.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for x in (a,b)]
        return tuple(torch.from_numpy(np.array(x.resize((256,256)),dtype=np.float32).transpose(2,0,1)/127.5-1) for x in (a,b))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('--side',choices=['left','right'],required=True); a=p.parse_args(); prepare(a.root,a.side)
