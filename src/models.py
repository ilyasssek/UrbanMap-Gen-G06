import torch
from torch import nn

def down(a,b,norm=True):
    return nn.Sequential(nn.Conv2d(a,b,4,2,1,bias=not norm), *([nn.BatchNorm2d(b)] if norm else []),nn.LeakyReLU(.2))
def up(a,b,drop=False):
    return nn.Sequential(nn.ConvTranspose2d(a,b,4,2,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),*([nn.Dropout(.5)] if drop else []))
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        ch=[3,64,128,256,512,512,512,512,512]
        self.enc=nn.ModuleList([down(ch[i],ch[i+1],i not in (0,7)) for i in range(8)])
        self.dec=nn.ModuleList([up(a,b,i<3) for i,(a,b) in enumerate(zip([512,1024,1024,1024,1024,512,256],[512,512,512,512,256,128,64]))])
        self.out=nn.Sequential(nn.ConvTranspose2d(128,3,4,2,1),nn.Tanh())
    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x); skips.append(x)
        for layer,s in zip(self.dec,reversed(skips[:-1])):
            x=torch.cat((layer(x),s),1)
        return self.out(x)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(down(6,64,False),down(64,128),down(128,256),nn.Conv2d(256,512,4,1,1,bias=False),nn.BatchNorm2d(512),nn.LeakyReLU(.2),nn.Conv2d(512,1,4,1,1))
    def forward(self,x,y): return self.net(torch.cat([x,y],1))
def init(m):
    if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d)):
        nn.init.normal_(m.weight,0,.02)
    elif isinstance(m,nn.BatchNorm2d):
        nn.init.normal_(m.weight,1,.02); nn.init.zeros_(m.bias)
