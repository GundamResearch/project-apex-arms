"""BK. Reference paired analyses. Point estimates are world means."""
from world_score import *
from branches import BK,INFO,FOOD,FOCUS,SWITCH,GUILD,TRAJECTORY
MAIN=['F_persist','F_alive_steps','F_end','F_east','F_kg_body','F_mass','F_head','F_hind','F_arm','F_flex','F_arc','F_grip',
      'F_L','F_A','F_J','F_G','F_use','F_per24','F_strong_arm','F_short_arm','E_arm','E_mind','E_held','joint_absolute_arm',
      'joint_absolute_area','joint_more_contacts','joint_arm_and_area','joint_joint_learning','F_learn','F_retain','F_social',
      'F_matching','gain_acc','F_abandon','F_approach','F_coverage','F_success','F_carrion','F_scavenging','F_large_route',
      'F_crown','F_girth','F_curve','F_neck','F_nflex','F_tail','F_depth','F_caudal','F_fitness','F_neural','F_daily','F_kill',
      'F_indirect','F_seen','F_injury','F_dental','F_hot','F_cold','F_fresh','F_shared','F_prefer','F_persist_policy',
      'S_persist','B_persist','S_kg_body','B_kg_body','S_vigil','B_vigil','S_escape','B_escape','S_armor','B_armor',
      'S_diet','B_diet','R_end','R_kg_body','R_persist','R_prefer','R_detour','R_scavenging','R_use','R_learn','assortment',
      'size_divergence','rho_arm_head','rho_length_area','rho_arm_neck','rho_arm_tooth','rho_learn_social','rho_learn_retain',
      'edge_focal_mass_hi','edge_focal_head_hi','edge_grazer_mass_lo','edge_browser_mass_hi']
def pairs():
    # (question, comparison display, first, second)
    for h in GUILD:
        for c in FOCUS[:-1]+list(SWITCH):
            yield 'mechanism',h,'all - '+c,(h,'all'),(h,c)
        if h=='HR':yield 'mechanism',h,'all - innate',(h,'all'),(h,'innate')
        for l,r in [('arms','base'),('behaviour','base'),('body','arms'),('free','off'),('shuffle','off')]:
            yield 'genes',h,l+' - '+r,(h,l),(h,r)
    for s in FOCUS+list(SWITCH):
        for u,v in [('H','H0'),('HR0','H'),('HR','HR0'),('HR','H'),('HR','H0'),('H0R','H0R0'),('HR','H0R'),('HR0','H0R0')]:
            yield 'guilds',s,u+' - '+v,(u,s),(v,s)
def compare(d,y):
    rec=[];e=[]
    rows={(r.food,r.regime,r.guild,r.branch):i for i,r in d.iterrows()}
    def emit(kind,focus,branch,id0,id1):
        # Observations are paired only if both arms measure the trait.
        a,b=rows[id0],rows[id1]
        tr={}
        k=y['F_end'][a];h=y['F_end'][b]
        for label in MAIN:
            u=y[label][a];v=y[label][b]
            if not np.isfinite(u).any() and not np.isfinite(v).any():continue
            pat=rowdiff(u,v,k,h)
            rec.append(dict(food=id0[0],regime=id0[1],type=kind,focus=focus,test=branch,cell=a,against=b,variable=label,**pat))
        e.append(dict(food=id0[0],regime=id0[1],type=kind,focus=focus,test=branch,cell=a,against=b,
           plus=int(np.sum((k>0)&(h==0))),minus=int(np.sum((h>0)&(k==0))),lost=int(np.sum((h==0)&(k==0))),
           live=int(np.sum((h>0)&(k>0)))))
    for f,r in product(FOOD,INFO):
        for kind,focus,branch,a,b in pairs():
            emit(kind,focus,branch,(f,r,*a),(f,r,*b))
    return pd.DataFrame(rec),pd.DataFrame(e)
def interaction(d,y):
    rows={(r.food,r.regime,r.guild,r.branch):i for i,r in d.iterrows()}
    records=[]
    for f,r in product(FOOD,INFO):
        def test(tag,label,aa,bb):
            a,b=aa;c,e=bb
            i=[rows[(f,r,*t)] for t in (a,b,c,e)]
            for v in MAIN:
                vals=y[v][i].copy()
                q=rowdiff(vals[0]-vals[1],vals[2]-vals[3])
                if q['n']:
                    records.append(dict(food=f,regime=r,test=tag,contrast=label,variable=v,**q))
        for u in ['all','base','noarm','off','shuffle','neutral']:
            test('rival adaptation x prey',u,(('HR',u),('HR0',u)),(('H0R',u),('H0R0',u)))
            test('introduction x prey',u,(('HR0',u),('H',u)),(('H0R0',u),('H0',u)))
        for a,b in [('H','H0'),('HR','HR0'),('HR','H0'),('HR','H0R')]:
            for u in ['neutral','noarm','shuffle','off','free']:
                test('guild x '+u,a+' - '+b,((a,'all'),(a,u)),((b,'all'),(b,u)))
    return pd.DataFrame(records)
def score():
    x,y=pack(BK,True,('trend',));d=emit(BK,x,y)
    print(x['metrics'],flush=True)
    # Mark controls where the guild was absent by design. This prevents mistaking an empty initial state for an extinction.
    d['rival_initialized']=[int(GUILD[h][1]!='absent') for h in d.guild]
    d['lost_focal']=np.rint(d.rep*(1.-d.F_persist)).astype(int)
    d['lost_rivals']=np.where(d.rival_initialized>0,np.rint(d.rep*(1.-d.R_persist)),np.nan)
    d.to_csv(BK/'cells.csv',index=False)
    assert not np.any((y['F_end']==0)&(y['F_alive_steps']>1))
    q=d.query("guild=='HR' and branch=='all'")
    print(q['food regime F_persist F_kg_body F_arm F_L joint_absolute_arm F_A F_held F_learn F_retain F_social F_matching E_arm E_mind R_persist S_kg_body B_kg_body'.split()].round(4).to_string(index=False),flush=True)
    print('upper',d.edge_focal_mass_hi.max(),'attempt coverage',d.F_unusable.mean(),'clamp',d.F_clamped.mean(),flush=True)
    contrasts,survival=compare(d,y)
    writegzip(contrasts,BK/'contrasts.csv.gz');writegzip(survival,BK/'discordance.csv.gz')
    writegzip(interaction(d,y),BK/'interactions.csv.gz')
    print('total contrasts',len(contrasts),flush=True)
if __name__=='__main__':score()
