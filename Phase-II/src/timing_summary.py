"""Analyze the two registered response rules and two secondary finite secants."""
from io_apex import *
from forecast import *
R=OUT/'timing'
# Keep the analysis CUDA independent. The same join as forecast_gpu.combine.
def load(folder=R,n=8):
    k=['block','spectrum','world','f','pre','length','h','amp']
    out=[]
    for j in range(n):
        for style in ['ends','log']:
            pair=[]
            for stage in ['calibrate','pulse']:
                stem=folder/f'{stage}_{style}_{j}'
                assert sha(stem.with_suffix('.csv.gz'))==get(stem.with_suffix('.json'))['sha256']
                pair.append(pd.read_csv(stem.with_suffix('.csv.gz')))
            out.append(pair[0].merge(pair[1],on=k,validate='one_to_one',how='outer'))
    ans=pd.concat(out,ignore_index=True)
    assert len(ans)==n*8*2*len(POINTS)*len(AMPLITUDES)*len(HORIZONS)*len(STARTS)*len(LENGTHS)
    assert not ans.isna().any().any()
    return ans
def metrics(ys,ps,minimum):
    err=ps-ys
    ref=np.linalg.norm(ys)
    eps=1.e-12
    N=np.abs(ys)>=minimum
    neg=ys<=-minimum
    pos=ys>=minimum
    pred_neg=ps<0.
    def prop(a):return np.mean(a) if len(a) else np.nan
    return dict(n=len(ps),rmse=np.sqrt(np.mean(err**2)),norm=np.linalg.norm(err)/ref,mae=np.mean(np.abs(err)),target_mae=np.mean(abs(ys)),
        p95=np.quantile(abs(err),.95),maximum=np.max(abs(err)),signed_error=np.mean(err),nzero=int(np.sum(np.abs(ys)<=eps)),
        all_sign=prop(ps*ys>0.),all_positive=prop(ys>0.),strong=int(N.sum()),neg=int(neg.sum()),sign=prop(ps[N]*ys[N]>0.),naive=prop(ys[N]>0.),
        negative_recall=prop(ps[neg]<0.),positive_recall=prop(ps[pos]>0.),negative_predictions=int(pred_neg[N].sum()),
        hit_negative=int(pred_neg[neg].sum()),false_negative_call=int(pred_neg[pos].sum()),pred_exact0=int(np.sum(ps==0)))
def analysis(h,group,traits=('x',)):
    rows=[]
    for fields,z in h.groupby(group):
        for trait in traits:
            for model in ('static','onset','fixed','secant','zero'):
                target=z['obs_'+trait].values
                pred=z[model+'_'+trait].values if model!='zero' else np.zeros_like(target)
                rows.append({**dict(zip(group,fields)),**dict(model=model,trait=trait),**metrics(target,pred,.01 if trait in ('x','pop') else .002)})
    return pd.DataFrame(rows)
def precheck(x):
    def nr(pre,a,spectrum,model):
        b=x[(x.pre==pre)&(x.amp==a)&(x.spectrum==spectrum)&(x.model==model)&(x.trait=='x')]
        assert len(b)==1
        return float(b.norm.iloc[0])
    a=nr(100,.04,'ends','onset')
    b=nr(100,.04,'ends','static')
    c=nr(100,1.,'ends','onset')
    d=nr(100,1.,'log','onset')
    e=nr(1600,.04,'ends','static')
    return dict(B1=a<.1 and a<.5*b,B2=c>.40 and c>=1.5*d,B3=e<.2,weak_onset=a,weak_static=b,large_onset=c,smooth_onset=d,long_static=e)
def run():
    v=load()
    group=['pre','spectrum','amp']
    r=analysis(v,group,('x','h','z','pop'))
    scores=precheck(r)
    print(scores)
    put(R/'checks.json',scores)
    r.to_csv(R/'predictions.csv',index=False)
    analysis(v,group+['length','h']).to_csv(R/'by_lag.csv',index=False)
    area=analysis(v,group+['block'])
    area.to_csv(R/'by_block.csv',index=False)
    bt=[dict(block=j,**precheck(t)) for j,t in area.groupby('block')]
    dump(R/'checks_by_block.csv',bt)
    # Retain outliers by absolute error and wrong-sign contrasts.
    v['onset_bias']=v.onset_x-v.obs_x
    bad=v[v.obs_x*v.onset_x<0].copy()
    bad['strength']=bad.obs_x.abs()
    bad.nlargest(100,'strength').to_csv(R/'wrong_sign.csv',index=False)
    v['magnitude']=v.onset_bias.abs()
    v.nlargest(100,'magnitude').to_csv(R/'large_errors.csv',index=False)
    print(r[(r.pre==100)&(r.model=='onset')&(r.trait=='x')][['spectrum','amp','n','norm','mae','sign','strong','naive','negative_recall']].round(4).to_string(index=False))
if __name__=='__main__':run()
