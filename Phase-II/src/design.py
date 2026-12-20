"""Conditional sampling envelopes. Not empirical posteriors or estimates of mutation rates."""
import numpy as np
from scipy.stats import qmc
from dataclasses import replace,asdict
from population import BASELINE,Food
from mechanics import DISTAL
SCALES={
    'stock':(8.75,11.75),'renewalS':(.87,1.43),'renewalL':(.6,1.1),
    'immigration':(.00002,.002),'injury':(.10,.44),'cost':(.32,.72),'convex':(1.35,2.65),
    'defence':(.80,1.50),'attack':(.56,.75),'maxintake':(2.6,4.),'interference':(.10,.26),
    'carry':(.47,.88),'agile_mass':(.075,.145),'large_mass':(.72,1.20),'search':(.26,.50),
    'turnslope':(2.05,3.75),'biteslope':(1.8,3.55),'jaw_offset':(-.20,.20),'agile_offset':(-.20,.20),
    'inc':(.58,.96),'travel':(.18,.52),'basal':(.67,.87),'head_eff':(.77,1.23),
    'support_cost':(.12,.44),'survival':(.15,.45),'selection':(.80,1.16),
    'sx':(.028,.052),'sh':(.009,.015),'sz':(.0055,.0105),'sd':(.022,.048),
    'distal':(2*DISTAL,0.),'balance':(0.,1.),'exp_bite':(.57,.78),
    'turn_gain':(.72,1.28),'shape':(.60,1.50),'tail':(-.10,.10),'heat':(0.,.55),'speed_scale':(.40,.90)
}
def envelope(k=5,seed=741216,spread=1.,sampler='sobol'):
    """A base-2 scrambled digital design or independent pseudorandom draws."""
    u=qmc.Sobol(len(SCALES),scramble=True,seed=seed).random_base2(k) if sampler=='sobol' else np.random.default_rng(seed).random((2**k,len(SCALES)))
    rows=[]
    for a in u:
        vals={}
        for v,(key,(lo,hi)) in zip(a,SCALES.items()):
            b=getattr(BASELINE,key)
            val=np.exp(np.log(lo)*(1-v)+np.log(hi)*v) if key=='immigration' else lo+v*(hi-lo)
            vals[key]=float(b+spread*(val-b))
        rows.append(replace(BASELINE,**vals))
    return rows
def designs():
    return {'ends':Food(),'log':Food(11,1.),'arithmetic':Food(11,1.,'linear'),'partial':Food(11,.25)}
def record(worlds,block=0):
    return [dict(world_id=i,block=block,**asdict(w)) for i,w in enumerate(worlds)]
