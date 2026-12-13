import json, time, argparse
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from scipy.ndimage import label, distance_transform_edt
from skimage.morphology import skeletonize
from models import Generator
from data import Maps

def rgb(t): return ((t.detach().cpu().numpy().transpose(1,2,0)+1)*127.5).clip(0,255).astype('uint8')
def mask(im,c):
    return cv2.inRange(cv2.cvtColor(im,cv2.COLOR_RGB2HSV),np.array(c['hsv_low']),np.array(c['hsv_high']))>0
def classic(im):
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    gray=cv2.createCLAHE(2,(8,8)).apply(gray)
    _,m=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
def metrics(p,t,tol=3):
    tp=(p&t).sum(); fp=(p&~t).sum(); fn=(~p&t).sum()
    ratio=lambda a,b: float(a/b) if b else float('nan')
    ps,ts=skeletonize(p),skeletonize(t)
    pl,n=label(ps,np.ones((3,3))); tl,_=label(ts,np.ones((3,3)))
    def dist(s):
        return distance_transform_edt(~s) if s.any() else np.full(s.shape,np.inf)
    dp,dt=dist(ps),dist(ts)
    pts=np.argwhere(ts); rng=np.random.default_rng(42)
    tp_conn=fp_conn=fn_conn=0
    if len(pts)>1 and ps.any():
        _,inds=distance_transform_edt(~ps,return_indices=True)
        for _ in range(500):
            a,b=pts[rng.choice(len(pts),2,replace=False)]
            a,b=tuple(a),tuple(b); true=tl[a]==tl[b]
            pred=dp[a]<=tol and dp[b]<=tol and pl[tuple(inds[:,a[0],a[1]])]==pl[tuple(inds[:,b[0],b[1]])]
            tp_conn+=true and pred; fp_conn+=not true and pred; fn_conn+=true and not pred
    elif len(pts)>1:
        fn_conn=1
    return dict(iou=ratio(tp,tp+fp+fn),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),components=n,break_rate=ratio(fn_conn,tp_conn+fn_conn),connection_precision=ratio(tp_conn,tp_conn+fp_conn),connection_recall=ratio(tp_conn,tp_conn+fn_conn),false_road_pixels=int((ps&(dt>tol)).sum()))
def evaluate(split):
    c=json.loads(Path('config.json').read_text()); dev='cuda' if torch.cuda.is_available() else 'cpu'
    ds=Maps(split); out=Path('outputs')/split; out.mkdir(parents=True,exist_ok=True)
    models={}
    for v in 'ABC':
        g=Generator().to(dev); state=torch.load(Path('runs')/v/'best.pt',map_location=dev,weights_only=True)
        if state['config']!=c: raise ValueError('Configuration changed after training')
        g.load_state_dict(state['generator']); models[v]=g.eval()
    rows=[]
    with torch.no_grad():
        for i,(x,y) in enumerate(ds):
            target=mask(rgb(y),c); aerial=rgb(x)
            for v in ['classic','A','B','C']:
                start=time.perf_counter()
                if v=='classic': pred=classic(aerial)
                else:
                    im=rgb(models[v](x[None].to(dev))[0]); pred=mask(im,c)
                    folder=out/v; folder.mkdir(exist_ok=True)
                    cv2.imwrite(str(folder/f'{i:05d}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
                elapsed=time.perf_counter()-start
                folder=out/(v+'_masks'); folder.mkdir(exist_ok=True)
                cv2.imwrite(str(folder/f'{i:05d}.png'),pred.astype('uint8')*255)
                rows.append(dict(tile=ds.paths[i],model=v,seconds=elapsed,**metrics(pred,target,c['tolerance'])))
    df=pd.DataFrame(rows); df.to_csv(out/'per_image.csv',index=False)
    summary=df.groupby('model').mean(numeric_only=True)
    rng=np.random.default_rng(42)
    for v,g in df.groupby('model'):
        a=g.iou.dropna().to_numpy()
        if len(a):
            lo,hi=np.quantile([rng.choice(a,len(a),replace=True).mean() for _ in range(2000)],[.025,.975])
            summary.loc[v,'iou_ci_low']=lo; summary.loc[v,'iou_ci_high']=hi
    summary.to_csv(out/'summary.csv'); print(summary.to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=['val','test'],default='val'); evaluate(p.parse_args().split)
