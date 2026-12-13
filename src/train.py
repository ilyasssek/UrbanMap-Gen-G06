import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from models import Generator,Discriminator,init
from losses import edge_loss,road,topology
from data import Maps

def train(version,epochs=None):
    c=json.loads(Path('config.json').read_text()); seed=c['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',dev,flush=True)
    g=Generator().to(dev); d=Discriminator().to(dev); g.apply(init); d.apply(init)
    og=torch.optim.Adam(g.parameters(),lr=c['lr'],betas=(.5,.999)); od=torch.optim.Adam(d.parameters(),lr=c['lr'],betas=(.5,.999))
    bce=nn.BCEWithLogitsLoss(); l1=nn.L1Loss()
    tr=DataLoader(Maps('train',True),batch_size=c['batch'],shuffle=True); va=DataLoader(Maps('val'),batch_size=c['batch'])
    out=Path('runs')/version; out.mkdir(parents=True,exist_ok=True); best=float('inf'); start=time.time()
    for epoch in range(epochs or c['epochs']):
        g.train(); d.train(); total=0
        for x,y in tr:
            x,y=x.to(dev),y.to(dev); fake=g(x)
            od.zero_grad(); real=d(x,y); f=d(x,fake.detach())
            dl=(bce(real,torch.ones_like(real))+bce(f,torch.zeros_like(f)))/2; dl.backward(); od.step()
            for p in d.parameters(): p.requires_grad_(False)
            og.zero_grad(); f=d(x,fake); gl=bce(f,torch.ones_like(f))+c['lambda_l1']*l1(fake,y)
            if version in ('B','C'): gl=gl+c['lambda_edge']*edge_loss(fake,y)
            if version=='C': gl=gl+c['lambda_topology']*topology(road(fake,c),road(y,c).detach())
            gl.backward(); og.step(); total+=gl.item()*len(x)
            for p in d.parameters(): p.requires_grad_(True)
        g.eval(); val=0
        with torch.no_grad():
            for x,y in va: val+=l1(g(x.to(dev)),y.to(dev)).item()*len(x)
        val/=len(va.dataset); row={'epoch':epoch+1,'train_loss':total/len(tr.dataset),'val_l1':val,'seconds':time.time()-start}
        print(row,flush=True)
        with (out/'history.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        state={'generator':g.state_dict(),'discriminator':d.state_dict(),'og':og.state_dict(),'od':od.state_dict(),'epoch':epoch+1,'config':c,'version':version}
        torch.save(state,out/'last.pt')
        if val<best: best=val; torch.save(state,out/'best.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('version',choices=['A','B','C']); p.add_argument('--epochs',type=int); a=p.parse_args(); train(a.version,a.epochs)
