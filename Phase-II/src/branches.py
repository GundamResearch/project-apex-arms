"""BK. Paired biological and information interventions within evolving communities."""
from regional import *
BK=BH/'branches'
K=458309316
FOOD=dict(usual={},thin=dict(meal=.09,resource=.62,fecund=.87,days=4.8,excess=.30),
         delayed=dict(meal=.14,resource=.82,days=2.8,excess=.60,maturation=.18))
INFO=dict(ordinary=dict(predictable=.9,contrast=1.),wind=dict(predictable=0.,contrast=2.),
          stable=dict(predictable=1.,contrast=2.),flip=dict(predictable=1.,contrast=2.,flip=1.))
FOCUS=['root','base','arms','body','behaviour','fixedarm','fixedmind','all']
# The forelimb and updating switches are shared across predators. Innate knockout is focal.
SWITCH=dict(noarm=dict(contact=0.),shuffle=dict(fake=1.),off=dict(learning=0.),alone=dict(social=0.),
            free=dict(mindcost=0.),neutral=dict(neutral=1.))
GUILD=dict(H0=(False,'absent'),H=(True,'absent'),H0R0=(False,'fixed'),HR0=(True,'fixed'),H0R=(False,'evolving'),HR=(True,'evolving'))
class Endpoints:
    """Last exposed generation. Compute products BEFORE summing over animals."""
    names=('observed','absolute_arm','absolute_area','absolute_tooth','absolute_head','absolute_hind','absolute_tail',
         'absolute_neck','arm_and_area','joint_learning','more_contacts','strong_contacts','inherited_uptake','social','visual','olfactory',
         'attempt','stop','fresh_meat','harm','memory_joint','length_area_prod','arm_head_prod','arm_neck_prod',
         'arm_tooth_prod','arm_social_prod','learn_head_prod','learn_detour_prod','learn_social_prod','mass_arm_prod',
         'any_maintenance','activity','absolute_bite','forelimb_numerator','with_signal','contact_rate_cond','contact_sum_active',
         'near_max_arc','near_max_coverage','mature_risk','dental_clamp','arm_usage','loggrip','learn_retain_prod')
    def __init__(self,sim):self.out=None
    def __call__(self,s):
        if s.index!=s.steps-1:return
        xp=s.xp;cap=s.cap
        mask=xp.arange(cap)[None,:]<s.pop[:,:,0].reshape(-1,1)
        g=s.pool[:,:cap].transpose(2,0,1)
        y=s.report[:,:cap].transpose(2,0,1)
        a=g[0]/3
        strong=(g[3]>np.log(1.25))&(g[4]>np.log(1.20))&(g[6]>0.)
        out=(mask,xp.exp(a+g[3]),xp.exp(2*a+g[4]),xp.exp(a+g[7]),xp.exp(a+g[1]),xp.exp((1+3*an.DISTAL)*a+g[2]),
          xp.exp(a+g[10]),xp.exp(a+g[13]),strong,(g[19]>.3)&(g[20]>.5),y[12]>0.,strong&(y[12]>0.),
          g[19]+g[20],g[24],xp.exp(g[17]),xp.exp(g[18]),y[3],y[0]-y[3],y[36],y[8]+y[9],g[19]*g[20]*(1+g[24]),
          g[3]*g[4],g[3]*g[1],g[3]*g[13],g[3]*g[7],g[3]*g[24],g[19]*g[1],g[19]*g[23],g[19]*g[24],g[0]*g[3],
          y[24],y[7],an.F0*xp.exp(2.*(a+g[1])),(g[3]>.09531017980432493)&(g[4]>.09531017980432493),
          (g[24]>.15)&(g[19]>.24),y[12]/xp.maximum(1.,y[4]),y[12],g[5]>.61,g[15]>1.66,y[28],y[18],y[14],g[6],g[19]*g[20])
        assert len(Endpoints.names)==len(out)
        v=xp.stack([xp.where(mask,k,0.).reshape(s.w,-1).sum(axis=1,dtype='f8') for k in out],axis=1)
        self.out=s.host(v)
def design():
    out=[]
    for i,(level,regime) in enumerate(product(FOOD,INFO)):
        for guild in GUILD:
            for branch in FOCUS+list(SWITCH)+(['innate'] if guild=='HR' else []):
                out.append(dict(block=i,food=level,regime=regime,guild=guild,branch=branch))
    return out
def make(d,j):
    h,r=GUILD[d['guild']]
    f=FOOD[d['food']];i=INFO[d['regime']]
    s=d['branch']
    return spec(seed=K+50000*int(d['block'])+j,prey=h,competitor=r,stage=s if s in FOCUS else 'all',
          variant='innate' if s=='innate' else 'default',controls=dict(account=1.)|f|i|SWITCH.get(s,{}))
TRAJECTORY=['focal.'+k for k in ['n','mass','head','hind','arm','flex','arc','grip','L','strong_arm','short_arm','coverage','learn','retain','prefer','persist','detour','social','carrion','seen','indirect','kill','held','fresh','shared','fitness','kg_body','area','hot','cold','neural','matched','latebest','earlybest']]
TRAJECTORY+=[k+'.'+v for k in ['rival'] for v in ['n','kg_body','arm','flex','learn','prefer','detour','carrion','fresh','shared']]
TRAJECTORY+=[k+'.'+v for k in GUILDS[2:] for v in ['n','kg_body','armor','vigil','escape','diet','hits','survival']]
TRAJECTORY+=['food.'+k for k in ('edible','removed','grass','woods','used_grass','used_woods')]
TICKS_BK=[0,15,47,95,143,191,231,263]
def run():
    run_panel(BK,design(),make,128,ticks=TICKS_BK,retain=TRAJECTORY,width=384,observer=Endpoints)
if __name__=='__main__':run()
