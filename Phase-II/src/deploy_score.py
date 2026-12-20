"""BP3. Reported effects are over lineages, never over individuals."""
from deployment import *
from world_score import *
from transmit_score import components
from scipy.stats import binomtest
def analyze(x,y):
    a,age,error=components(x)
    g=GEN2+['abs_length','abs_area']
    for i,key in enumerate(g):
        for col,j in enumerate(TXNAMES):
            y['d_'+key+'_'+j]=a[:,:,-1,i,col]
        if i<NG2:
            y['from_'+key]=x['initial'][:,:,i]
            y['last_'+key]=x['endpoint'][:,:,i]
    for j,key in enumerate(GEN2[26:]):
        y['F_'+key]=np.where(y['F_adult']>0,x['decision'][:,:,-1,j],np.nan)
    ok=y['F_persist']>0.
    for k,length,area in [('ratio',y['F_L'],y['F_A']),('absolute_ratio',y['joint_absolute_arm'],y['joint_absolute_area']),
                          ('geo',np.exp(y['F_arm']),np.exp(y['F_flex']))]:
        q=(length>=1.25)&(area>=1.20)&(y['F_G']>1.)
        if k=='geo':q=(length>=1.25)&(area>=1.20)&(y['F_grip']>0.)
        y['jointly_'+k]=(q&ok).astype(float)
        y['assisted_'+k]=(q&ok&(y['joint_strong_contacts']>0.)).astype(float)
    y['joint_contact_end']=np.where(ok,y['joint_strong_contacts'],0.)
    y['joint_arm_end']=np.where(ok,y['joint_arm_and_area'],0.)
    y['arm_short']=((y['F_L']<=.8)&ok).astype(float)
    y['arm_low']=((y['F_L']<=1./1.25)&(y['F_A']<=1./1.20)&(y['F_G']<1.)&ok).astype(float)
    return error


def pairs(d):
    lookup={(r.id,r.guild,r.stage,r.agency,r.use,r.arm):r.cell for r in d.itertuples()}
    for r in d.itertuples():
        x=r.id;u=r.guild;g=r.stage;a=r.agency;t=r.arm;b=r.use
        for label,other in [('use',(x,u,g,a,'off',t)),('whole',(x,u,'arms_only',a,b,t)),
              ('behaviour',(x,u,g,'obligate',b,t)),('filter',(x,u,g,a,b,'early')),
              ('sensitivity',(x,u,g,a,b,'central')),('guild',(x,'H0',g,a,b,t)),
              ('rival',(x,'H',g,a,b,t)),('predadapt',(x,'HR0',g,a,b,t)),
              ('preyadapt',(x,'H0R',g,a,b,t))]:
            if other not in lookup or lookup[other]==r.cell:continue
            if label in ('rival','predadapt','preyadapt') and u!='HR':continue
            if label=='filter' and t!='central':continue
            yield dict(label=label,cell=r.cell,ref=lookup[other],id=x,guild=u,stage=g,agency=a,use=b,arm=t)


def runall():
    x,y=pack(BPLUS,True,('duration','transmission','initial','endpoint','decision'))
    error=analyze(x,y)
    d=emit(BPLUS,x,y)
    drift=d.use.eq('off')&d.neutral
    uncontacted=d.use.eq('off')
    assert not np.any(x['adult'][uncontacted,:,FIELDS['focal.held']])
    drift_error=max(abs(y['d_arm_selection'][drift]).max(),abs(y['d_flex_selection'][drift]).max())
    assert drift_error<1.e-5
    fields='F_persist F_kg_body F_L F_A F_G F_J F_head F_neck F_nflex F_crown F_girth F_curve F_learn F_prefer F_persist_policy F_detour F_per24 F_fitness F_injury F_arm_use F_load_response joint_absolute_arm joint_absolute_area joint_arm_end joint_contact_end jointly_ratio assisted_ratio jointly_absolute_ratio jointly_geo arm_short arm_low'.split()
    for k in ['arm','flex','grip','arc','abs_length','abs_area','head','crown','neck','learn','mass','arm_use','load_response']:
        for term in ['selection','reflection','total']:fields.append('d_'+k+'_'+term)
    records=[];surv=[]
    for pair in pairs(d):
        u,v=pair['cell'],pair['ref']
        a,b=y['F_persist'][u],y['F_persist'][v]
        for key in fields:
            records.append(pair|dict(field=key,**rowdiff(y[key][u],y[key][v],a,b)))
        for key in ['F_persist','jointly_ratio','jointly_absolute_ratio','assisted_ratio','arm_low','arm_short']:
            q=y[key][u]-y[key][v]
            w,l=int(sum(q>0)),int(sum(q<0))
            surv.append(pair|dict(field=key,win=w,loss=l,exact=binomtest(w,l+w).pvalue if w+l else 1.))
    writegzip(pd.DataFrame(records),BPLUS/'contrasts.csv.gz')
    writegzip(pd.DataFrame(surv),BPLUS/'matches.csv.gz')
    put(BPLUS/'diagnostics.json',dict(telescope=error,neutral=drift_error))
    print(x['metrics'],error,drift_error)
    v=d.query("arm=='central' & guild=='HR' & agency=='obligate'")
    print(v[['id','stage','use','F_persist','F_L','F_A','F_G','F_per24','jointly_ratio','jointly_absolute_ratio','d_arm_selection','d_flex_selection']].round(4).to_string(index=False))
if __name__=='__main__':runall()
