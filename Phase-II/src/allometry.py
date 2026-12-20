"""BI2. Transfer and allometry sensitivity."""
from regional import *
BI2=BH/'allometry'
K0=691730556
C=[
    dict(days=2.4,meal=.17,excess=1.,resource=1.,fecund=1.),
    dict(days=4.8,meal=.09,excess=.30,resource=.62,fecund=.87),
    dict(days=2.,meal=.25,excess=.65,resource=1.35,fecund=1.11)]
RATIOS=[2./3.,.75,1.]
def layout():
    v=[]
    for c,ft,a,b,e in product(range(3),[.0,.5,1.],[1.,2.],RATIOS,RATIOS):
        v.append(dict(kind='cross',context=c,label='reference' if (b,e,a,ft)==(.75,.75,1.,.5) else 'contrast',
          pars=dict(account=a,fmr=ft,intake_exp=b,bid_exp=e)))
    for c in range(3):
        def add(name,edit=None,**params):
            v.append(dict(kind='single',context=c,label=name,pars=edit or {},**params))
        add('old',dict(account=0.))
        add('no_access',dict(excess=0.))
        add('no_scav',dict(scav=0.),variant='noscan')
        add('high_bid',dict(bid=105.))
        add('low_bid',dict(bid=22.))
        add('high_sink',dict(sink=3.))
        add('low_sink',dict(sink=.15))
        add('thin_herds',dict(herd=8.))
        add('thick_herds',dict(herd=60.))
        add('timed',dict(handling_time=1.))
        add('timed_herds',dict(handling_time=1.,herd=20.*C[c]['days']/2.4))
        for z in (.05,.125,.25,.375):add('maturation'+str(z),dict(maturation=z))
        for name in ('wallup','narrow','floor','pfloor','pwall','pup','masslock','preylock','f_lock'):add(name,variant=name)
        add('fixed_prey',prey=False)
        add('neutral',dict(neutral=1.))
        for t in (8,48):
            add('trials'+str(t),turns=t)
            add('scaled_trials'+str(t),dict(herd=t*20./24.),turns=t)
        for x in (2,4):
            add('clock'+str(x),clock=x)
            add('drift'+str(x),dict(mut=x**(-.5)),clock=x)
    return v
def make(q,j):
    c=q['context']
    return spec(seed=K0+c*5000+j,prey=q.get('prey',True),controls=dict(account=1.)|C[c]|q['pars'],variant=q.get('variant','default'))
def run():
    history=['focal.'+k for k in ('n','kg_body','mass','head','arm','learn','retain','social','carrion','held','kill','fresh','shared')]
    history.extend(k+'.'+v for k in GUILDS[1:] for v in ['n','kg_body'])
    run_panel(BI2,layout(),make,rep=128,retain=history)
if __name__=='__main__':run()
