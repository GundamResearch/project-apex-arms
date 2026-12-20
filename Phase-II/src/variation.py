"""Recount an external quantitative-variation dataset and set analogy scales.
No inferred Tyrannosaurus genotype or calibrated generation time.
"""
from io_apex import *
from functools import lru_cache
import numpy as np,pandas as pd
DATA=RAW/'YP_2021-03-02_data.csv'
MEASURES=('h2','CVA')
TRAITS=('body mass','bill depth','tarsus length')
ALT=('bill width','bill length','wing length')
@lru_cache(maxsize=1)
def groups():
    a=pd.read_csv(DATA)
    # Preserve availability definitions in the R notebook. #DIV/0! is a
    # nonempty SE.CVA cell. A stricter alternative flags this separately.
    return {m:a.dropna(subset=[m,'SE.'+m,'species.latin','n']).copy() for m in MEASURES}
def adult(d,kind='bird'):
    return d[(d['taxonomic.class'].str.strip()==kind)&(d.maturity=='mature')]
def summarise(y):
    rows=[]
    for cat in ('bird','mammal'):
        for m,d in y.items():
            d=adult(d,cat)
            for trait in TRAITS+ALT:
                a=d[d['trait.2']==trait]
                v=a.groupby('species.latin')[m].median()
                if not len(v):continue
                jack=[np.median(v.drop(x)) for x in v.index] if len(v)>1 else [np.nan]
                u=a[(a[m]>=0)&(a[m]<=1 if m=='h2' else a[m]>0)&pd.to_numeric(a['SE.'+m],errors='coerce').notna()]
                rows.append(dict(taxon=cat,trait=trait,measure=m,species=len(v),studies=a['study.ID'].nunique(),n=len(a),minimum=v.min(),
                    maximum=v.max(),median_species=v.median(),median_rows=a[m].median(),jack_min=min(jack),jack_max=max(jack),
                    valid_only=u.groupby('species.latin')[m].median().median()))
    return pd.DataFrame(rows)
@lru_cache(maxsize=1)
def reference():
    t=summarise(groups())
    b=t[t.taxon=='bird'].set_index(['trait','measure'])
    h=np.array([b.loc[k,'h2'].median_species for k in TRAITS])
    cv=np.array([b.loc[k,'CVA'].median_species for k in TRAITS])*.01
    # Approximate the small raw relative variances in independent log traits.
    sd=np.sqrt(np.log1p(cv**2))
    return sd,sd*np.sqrt((1.-h)/h)
def verify_quadrupeds(dest):
    import xlrd
    sheet=xlrd.open_workbook(str(RAW/'1741-7007-10-60-S1.XLS')).sheet_by_index(0)
    data=pd.DataFrame([sheet.row_values(i) for i in range(1,sheet.nrows)],columns=sheet.row_values(0))
    v=data[pd.to_numeric(data['Body Mass (g)'],errors='coerce').notna()].copy()
    assert (len(v),sum(v['Higher Clade']=='Amphibia'))==(255,8)
    a=v[~v['Higher Clade'].eq('Amphibia')].copy()
    a['C']=a['Humerus Circumference'].astype(float)+a['Femur Circumference'].astype(float)
    a['M']=a['Body Mass (g)'].astype(float)
    a['use']=~a['Family'].eq('Talpidae')
    a['published_1']=10.**(2.749*np.log10(a.C)-1.104)
    a['published_2']=10.**(2.754*np.log10(a.C)-1.097)
    q=a.loc[a.use].copy()
    assert (len(a),len(q))==(247,245)
    q['out_clade']=np.nan
    for clade,k in q.groupby('Higher Clade'):
        y=q[q['Higher Clade']!=clade]
        coef=np.polyfit(np.log10(y.C),np.log10(y.M),1)
        q.loc[k.index,'out_clade']=10.**np.polyval(coef,np.log10(k.C))
    b,m=np.polyfit(np.log10(q.C),np.log10(q.M),1)
    calc=10.**(b*np.log10(q.C)+m)
    assert abs(b-2.749)<.001 and abs(m+1.104)<.001
    rec=dict(total=len(a),reference=len(q),slope=b,intercept=m,n_clades=q['Higher Clade'].nunique(),
        ppe_all=(a.published_1/a.M-1).abs().mean(),ppe_refit=(calc/q.M-1).abs().mean(),
        ppe_published=(q.published_1/q.M-1).abs().mean(),ppe_out=(q.out_clade/q.M-1).abs().mean(),
        log_error_lo=np.quantile(np.log(q.out_clade/q.M),.1),log_error_hi=np.quantile(np.log(q.out_clade/q.M),.9))
    a['out_clade']=q['out_clade']
    a.to_csv(dest/'quadrupeds.csv',index=False)
    put(dest/'quadruped_summary.json',rec)
    print(rec)
    return b,m
def report():
    dest=OUT/'observations';dest.mkdir(exist_ok=True,parents=True)
    y=groups();x=summarise(y)
    x.to_csv(dest/'variation_summary.csv',index=False)
    rows=[]
    counts={}
    for m,d in y.items():
        counts[m]=dict(estimates=len(d),species=d['species.latin'].nunique(),studies=d['study.ID'].nunique(),
            missing_numeric_SE=int(pd.to_numeric(d['SE.'+m],errors='coerce').isna().sum()))
        a=adult(d)
        for _i,u in a[a['trait.2'].isin(TRAITS+ALT)].iterrows():
            rows.append(dict(estimate=int(u['estimate.ID']),study=int(u['study.ID']),year=int(u.year),species=u['species.latin'],
                       trait=u['trait.2'],measure=m,value=u[m],method=u['method'],source_trait=u.trait,n=int(u.n)))
    assert [list(counts[m].values())[:3] for m in MEASURES]==[[1822,68,214],[378,23,52]]
    dump(dest/'variation_rows.csv',rows)
    va,ve=reference()
    met=dict(traits=TRAITS,counts=counts,log_additive_sd=va.tolist(),log_environmental_sd=ve.tolist(),
        additive_relative_to_total=(va**2/(va**2+ve**2)).tolist(),new_sd_if_ratio_001=(np.sqrt(.001)*ve).tolist())
    put(dest/'variation.json',met)
    # Audit mass values from Table 2 of Wosik & Evans by their rounded input relation.
    e=pd.read_csv(RAW/'edmonto_mass.csv')
    assert len(e)==11 and not e.specimen.duplicated().any()
    b,m=verify_quadrupeds(dest)
    e['hc_fc_recomputed']=10.**(2.749*np.log10(e.HC_FC_mm)-1.104-3.)
    e['hc_fc_full']=10.**(b*np.log10(e.HC_FC_mm)+m-3.)
    e['hc_fc_phylogenetic']=10.**(2.754*np.log10(e.HC_FC_mm)-1.097-3.)
    e['DME_recomputed']=5786.*(e.HC_FC_mm/727.)**3
    e['inter_relative_error']=e.hc_fc_recomputed/e.inter_kg-1.
    e['DME_relative_error']=e.DME_recomputed/e.DME_kg-1.
    e['full_error']=e.hc_fc_full/e.inter_kg-1.
    e['alt_error']=e.hc_fc_phylogenetic/e.inter_kg-1.
    assert abs(e.inter_relative_error).max()<.002 and abs(e.DME_relative_error).max()<.0005
    e.to_csv(dest/'edmonto_check.csv',index=False)
    print(met)
    print(e[['inter_relative_error','DME_relative_error']].abs().max())
if __name__=='__main__':report()