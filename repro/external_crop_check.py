from .external_diagnosis import *

def experiment():
    rows=[]
    batch=[]
    def flush():
        preds=infer([x[-1] for x in batch])
        for (db,name,g,site,gt,lv,dy,dx,_),pred in zip(batch,preds,strict=True):
            full=np.zeros_like(gt)
            full[dy:-dy,dx:-dx]=pred==1
            score=dice(gt,full)
            rows.append(dict(db=db,name=name,group=g,site=site,original=lv,crop=score,change=score-lv,
                             lost_gt=1-gt[dy:-dy,dx:-dx].sum()/gt.sum()))
        batch.clear()
    for db,name,g,site,im,gt,n,lv in cases():
        dy,dx=[round(s*.1) for s in im.shape]
        batch.append((db,name,g,site,gt,lv,dy,dx,im[dy:-dy,dx:-dx].astype(np.float32)))
        if len(batch)==4:flush()
        if len(rows)%200==0 and not batch:print(len(rows),flush=True)
    if batch:flush()
    assert len(rows)==1749
    write('fixed_center_crop.csv',rows)
    summaries=[]
    for k in ('CAMUS','Unity','CardiacUDC','G','R'):
        a=[r for r in rows if r['db']==k or r['site']==k]
        groups,j=np.unique([r['group'] for r in a],return_inverse=True)
        c=np.bincount(j)
        w=np.bincount(j,weights=[r['change'] for r in a])
        ii=np.random.default_rng(42).integers(len(groups),size=(10000,len(groups)))
        lo,hi=np.percentile(w[ii].sum(1)/c[ii].sum(1),[2.5,97.5])
        summaries.append(dict(dataset=k,n=len(a),groups=len(groups),**{t:np.mean([r[t] for r in a]) for t in ('original','crop','change')},
                              low=lo,high=hi,improved=sum(r['change']>0 for r in a),clipped=sum(r['lost_gt']>0 for r in a)))
    write('crop_summary.csv',summaries)

if __name__=='__main__':experiment()
