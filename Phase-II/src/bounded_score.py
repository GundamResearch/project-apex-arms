"""BQ1. Differential and persistence under alternative boundaries."""
from bounded import *
from transmit_score import components,overview
from world_score import *
from scipy.stats import binomtest
def contrast(d):
    lookup={(r.block,r.case,r.law,r.policy):r.cell for r in d.itertuples()}
    for i,a in d.iterrows():
        for k,item in [('base',(a.block,a['case'],a.law,'correct')),('boundary',(a.block,a['case'],'fold',a.policy)),
                   ('transfer',(a.block,'standard',a.law,a.policy)),('evolve',(a.block-1,a['case'],a.law,a.policy)),
                   ('rival',(a.block,a['case'],a.law,'innate'))]:
            if item not in lookup or i==lookup[item] or (k=='evolve' and a.herb!='full'):continue
            yield k,i,lookup[item]
def summary():
    x,y=pack(BQ,True,('duration','transmission','initial','endpoint','walls'))
    a,ages,error=components(x)
    for j,key in enumerate(x['plan']['wallgenes']):
        for h,w in enumerate(x['plan']['walls']):y['allele_'+key+'_'+w]=safe(x['walls'][:,:,j,h],y['F_end'])
    for i,label in enumerate(AG):
        if label not in ['arm','flex','learn','retain','social','carrion','mass','detour']:continue
        for k,u in enumerate(TXNAMES):y['term_'+label+'_'+u]=a[:,:,-1,i,k]
        y['start_'+label]=x['initial'][:,:,i]
        y['finish_'+label]=x['endpoint'][:,:,i]
    d=emit(BQ,x,y)
    writegzip(overview(x,y,a,ages),BQ/'effects.csv.gz')
    fields='F_persist F_adult F_end F_alive_steps F_occupied E_arm E_mind F_learn F_retain F_social F_arm F_flex F_L F_A F_detour F_matching F_success F_per24 F_kg_body F_scavenging F_neural gain_acc F_abandon S_kg_body B_kg_body R_kg_body F_carrion R_persist'.split()
    fields.extend(k for k in y if k.startswith(('allele_','term_','start_','finish_')))
    effects=[];disagree=[]
    for label,i,j in contrast(d):
        record=dict(label=label,cell=i,ref=j,case=d.iloc[i]['case'],block=d.iloc[i].block,law=d.iloc[i].law,policy=d.iloc[i].policy)
        alive=y['F_persist']
        for k in fields:
            effects.append(record|dict(key=k,**rowdiff(y[k][i],y[k][j],alive[i],alive[j])))
        u=alive[i]-alive[j]
        cnt=int(abs(u).sum());win=int((u>0).sum());loss=cnt-win
        disagree.append(record|dict(win=win,loss=loss,exact=binomtest(win,cnt).pvalue if cnt else 1.))
    writegzip(pd.DataFrame(effects),BQ/'differences.csv.gz')
    pd.DataFrame(disagree).to_csv(BQ/'discordant.csv',index=False)
    checks=dict(residue=error,xtotal=int(ages[:,:,-1].sum()),worlds=x['metrics']['count'],
         drift_max=float(abs(a[d.index[d.policy=='drift'],:,:,:,1]).max()))
    assert checks['drift_max']<1.e-5
    put(BQ/'checks.json',checks)
    print(x['metrics'],checks)
    print(d.query("block==1 & case=='standard'")[['law','policy','F_persist','F_learn','F_retain','term_learn_selection','term_learn_reflection','term_learn_total','allele_learn_below01']].round(4).to_string(index=False))
if __name__=='__main__':summary()
