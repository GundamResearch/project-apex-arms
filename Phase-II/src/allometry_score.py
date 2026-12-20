from world_score import *
from allometry import BI2
def score():
    x,y=pack(BI2)
    d=emit(BI2,x,y)
    print(x['metrics'])
    v=[]
    for i,g in d.iterrows():
        j=d.index[(d.label=='reference')&(d.context==g.context)][0]
        for label in ['F_persist','R_persist','S_persist','B_persist','F_kg_body','F_head','F_L','F_A','F_arm','F_J','F_G','F_learn','F_retain',
                     'F_strong_arm','F_use','F_per24','F_carrion','F_scavenging','F_coverage','S_kg_body','B_kg_body','R_kg_body','edge_focal_mass_hi','E_arm','E_mind']:
            v.append(dict(cell=i,ref=j,name=label,**rowdiff(y[label][i],y[label][j],y['F_end'][i],y['F_end'][j])))
    writegzip(pd.DataFrame(v),BI2/'differences.csv.gz')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',category=RuntimeWarning)
        print(d[d.label.isin(['reference','old','no_scav','maturation0.125','maturation0.25','maturation0.375','wallup','narrow','neutral','pwall','clock4','drift4'])][
          'context label F_persist F_kg_body F_L F_strong_arm F_learn F_retain edge_focal_mass_hi'.split()].round(3).to_string(index=False))
if __name__=='__main__':score()
