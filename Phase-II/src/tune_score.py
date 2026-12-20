"""Held-out contrasts, preserving selection on training."""
from tune import *
def run():
    outcomes=[];rows=[];selected=[]
    for n in STEPS:
        for k,branch in enumerate(BRANCHES):
            training,study=read('train',n,k)
            f=int(study['nonzero'])
            assert f==np.argmax(training[:,:,:,0].mean(0).max(1)[1:])+1
            for j,q in enumerate(study['winners']):
                selected.append(dict(turns=n,branch=branch[0],j=j,chosen=j==f,gain=INVEST[j,0],retention=INVEST[j,1],p=q,
                    prefer=POLICY[q,0],persist=POLICY[q,1],detour=POLICY[q,2],score=study['train'][j]))
            for phase in ['historic','mixed']:
                arr,info=read(phase,n,k)
                assert study['sha']==info['training_sha']
                def gain(i,j,metric=31):return arr[:,:,i,metric]-arr[:,:,j,metric]
                def obs(i):return arr[:,:,i,15]/arr[:,:,i,0]
                v=dict(innate=arr[:,:,0,31],learner=arr[:,:,f,31],net=gain(f,0),founder=gain(1,0),
                    decision=gain(f,8),shuffled=gain(f,9),free=gain(10,0),same_pref=gain(11,0),same_pref2=gain(f,12),matches=obs(f)-obs(0),
                    food=gain(f,0,6)/n,abandon=-gain(f,0,3)/n,kill=gain(f,0,5)/n)
                d=dict(phase=phase,turns=n,branch=branch[0],paid_best=f,gain=INVEST[f,0],retention=INVEST[f,1])
                data=d.copy()
                for label,x in v.items():
                    y=x.mean(1);s=x.std(1,ddof=1)/np.sqrt(x.shape[1])
                    data.update({label:y.mean(),label+'_MCSE':np.sqrt(np.sum(s*s))/len(y),
                          label+'_q05':np.quantile(y,.05),label+'_q95':np.quantile(y,.95),label+'_positive':np.sum(y>0),
                          label+'_clear':np.sum(y>2.365*s),label+'_lost':np.sum(y< -2.365*s)})
                for i in range(len(arr)):rows.append(dict(**d,id=i,**{k:x[i].mean() for k,x in v.items()}))
                outcomes.append(data)
    pd.DataFrame(selected).to_csv(ALT/'selected.csv',index=False)
    d=pd.DataFrame(outcomes)
    pd.DataFrame(rows).to_csv(ALT/'rows.csv',index=False)
    d.to_csv(ALT/'out_of_sample.csv',index=False)
    print(d.query('phase=="historic"')[['turns','branch','gain','retention','net','net_MCSE','net_clear','net_lost','decision','matches','same_pref']].round(4).to_string(index=False))
if __name__=='__main__':run()