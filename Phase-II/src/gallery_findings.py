"""Effect atlas. Read only production contrast tables. Preserve signs and original multiplicity families."""
from gallery_planet import DATA,ROOT,Path,save_js,sha
import numpy as np, pandas as pd, json, sys
W=ROOT/'results/ecosystem/worlds'
def package():
    files={}
    out={}
    def read(p):
        f=W/(p+'.csv')
        files[p]=dict(path=f.relative_to(ROOT).as_posix(),sha=sha(f))
        return pd.read_csv(f)
    def add(key,label,f,row,*,ab=None,s='estimate',lo='low',hi='high',n='n',fams='family',
            sign=None,g='mcse',exact=False,**rest):
        vals=lambda k:row[k] if isinstance(k,str) else k
        entry=dict(id=label,file=f,n=int(vals(n)),fam=int(vals(fams)),e=float(vals(s)),lo=float(vals(lo)),hi=float(vals(hi)),se=float(vals(g)))|rest
        if ab:
            v=[float(vals(x)) for x in ab];entry.update(a=v[0],b=v[1])
            np.testing.assert_allclose(v[0]-v[1],entry['e'],rtol=5e-10,atol=3e-12)
        if sign:
            win,loss=[int(vals(x)) for x in sign]
            same=entry['n']-win-loss
            assert min(win,loss,same)>=0
            entry.update(win=win,loss=loss,same=same)
        if exact:
            entry.update(xlo=float(row['exact_lo']),xhi=float(row['exact_hi']))
        assert entry['lo']<=entry['e']<=entry['hi']
        out.setdefault(key,[]).append(entry)
    f='handling/confirmation/pooled'
    v=read(f).query('outcome=="persistence"').iloc[0]
    add('grip','expanded',f,v,ab=['treated','blocked'],s='change',g='se',n='pairs',fams=1,sign=['win','loss'])
    for kind in ('negative','confirmation'):
        f='handling/'+kind+'/effects'
        for v in read(f).query('outcome=="persistence"').to_dict('records'):
            add('grip',str(round(v['rom']*40))+'_'+v['name'],f,v,ab=['on','off'],sign=['better','worse'],exact=True)
            assert abs((v['better']-v['worse'])/v['n']-v['estimate'])<1e-12
    f='gesture/main/interactions'
    d=read(f)
    for v in d.query('outcome=="selected_allocation"').sort_values(['scope','rom','name'],ascending=[False,True,True]).to_dict('records'):
        add('shaft',v['scope']+'_'+str(round(v['rom']*40))+'_'+v['name'],f,v,ab=['joint','alone'])
    for sub in ('main','extra'):
        f='windows/'+sub+'/contrasts'
        for v in read(f).to_dict('records'):
            key='life' if sub=='main' else {('whole','never'):'context',('first32','last32'):'window',('first32','never'):'early'}[v['first'],v['second']]
            ab=[v['success_'+k]/v['total'] for k in 'ab']
            name=(v['first']+'_'+v['second']) if sub=='main' else v['label']
            add(key,name,f,v,ab=ab,sign=['win','loss'],s='delta',g='se',lo='simul_t_lo',hi='simul_t_hi',n='total',
              exact=True,schedule=[v['delta_'+str(c)] for c in [1,4,8,16,32,80,232]]+[v['delta']])
    for sub in ('main','stress'):
        f='retention/'+sub+'/tests'
        source=read('retention/'+sub+'/means').set_index('label')
        for v in read(f).to_dict('records'):
            if sub=='main' and (v['a']!='7' or v['b']!='6'):continue
            k=v['outcome']
            ab=[source.loc[v[j],k] for j in 'ab']
            add(k,v['treatment'],f,v,ab=ab,live=[float(source.loc[v[j],'fertile_pair_live']) for j in 'ab'])
    f='interference/main/pooled'
    x=read(f).query('outcome=="persistence"')
    base=read('interference/main/endpoints').query('outcome=="persistence"').set_index(['panel','policy','access'])
    for v in x.to_dict('records'):
        k=v['effect']
        def at(p='whole',use='enabled'):
            return float(base.loc[(v['panel'],p,use),'mean'])
        q=dict(access=[at(),at(use='blocked')],total=[at(),at('silent')],information=[at(),at('disabled')])
        for p,b in (('total','silent'),('information','disabled')):
            q['access_by_'+p]=[at()-at(b),at(use='blocked')-at(b,'blocked')]
        add('contest'+('Low' if v['panel']=='low' else ''),k,f,v,ab=q[k],n='keys',sign=['positive','negative'])
    for k,a in out.items():assert len(a)==len({v['id'] for v in a})
    return dict(data=out,sources=files)
if __name__=='__main__':
    d=package()
    print({k:len(rows) for k,rows in d['data'].items()})
    print(save_js(DATA/'proof.js','APX_PROOF',d))
