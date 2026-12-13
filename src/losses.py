import torch
import torch.nn.functional as F

def edge(x):
    return x[:,:,:,1:]-x[:,:,:,:-1],x[:,:,1:,:]-x[:,:,:-1,:]
def edge_loss(x,y):
    return sum(F.l1_loss(a,b) for a,b in zip(edge(x),edge(y)))
def road(x,c):
    # Differentiable HSV, OpenCV scale H=0..180, S,V=0..255.
    rgb=(x+1)/2
    v,idx=rgb.max(1,keepdim=True); lo=rgb.min(1,keepdim=True).values
    delta=v-lo; r,g,b=rgb.split(1,1)
    h=torch.where(idx==0,((g-b)/(delta+1e-6))%6,torch.where(idx==1,(b-r)/(delta+1e-6)+2,(r-g)/(delta+1e-6)+4))*30
    s=delta/(v+1e-6)*255
    z=[h,s,v*255]; out=torch.ones_like(v)
    for i,t in enumerate(z):
        a,b=c['hsv_low'][i],c['hsv_high'][i]
        if a>0: out=out*torch.sigmoid((t-a)/5)
        if b<(180 if i==0 else 255): out=out*torch.sigmoid((b-t)/5)
    return out
def erode(x):
    return torch.minimum(-F.max_pool2d(-x,(3,1),1,(1,0)),-F.max_pool2d(-x,(1,3),1,(0,1)))
def skeleton(x,n=15):
    def opening(t): return F.max_pool2d(erode(t),3,1,1)
    s=F.relu(x-opening(x))
    for _ in range(n):
        x=erode(x); d=F.relu(x-opening(x)); s=s+F.relu(d-s*d)
    return s
def topology(p,t):
    sp,st=skeleton(p),skeleton(t)
    dims=(1,2,3); eps=1e-6
    a=((sp*t).sum(dims)+eps)/(sp.sum(dims)+eps)
    b=((st*p).sum(dims)+eps)/(st.sum(dims)+eps)
    return (1-2*a*b/(a+b+eps)).mean()
