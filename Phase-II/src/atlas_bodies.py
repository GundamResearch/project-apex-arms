"""Four 25-segment reconstructions for the directional summary."""
from portrait_records import *
D=OUT/'release/directions'
R=L.parent/'Atlas'
def main():
    R.mkdir(exist_ok=True)
    examples=pd.read_csv(D/'examples.csv')
    pop=pd.read_csv(D/'pool.csv');recipe=get(D/'traits.json')
    series=pd.read_csv(D/'candidates.csv').set_index('cell')
    err=0.
    for b,a in pop.groupby('cell'):
        q=series.loc[b]
        assert len(a)==q.n and a.rep.iloc[0]==q.rep
        ref=np.array([np.exp(a.mass).mean()*ax.M0,np.exp(a.arm).mean(),np.exp(a.flex).mean(),np.exp(a.grip).mean(),
                      np.exp(a.mass/3+a.arm).mean(),a.learn.mean(),np.mean(1./(1.+np.exp(-a.coat)))])
        v=q[['kg_body','L','A','G','absolute','learn','coverage']].to_numpy('d')
        err=max(err,float(np.max(abs(ref-v)/np.maximum(1.,abs(v)))))
        assert err<1.e-11
    compile_models(D,R,recipe,examples,err,True)
    h=pd.read_csv(D/'profiles.csv')
    print(h[['sample','kg','length','arm_kg','arm_ratio','absolute_ratio','head','neck','tooth','gain','retain','area','grip']].round(4).to_string(index=False))
if __name__=='__main__':main()