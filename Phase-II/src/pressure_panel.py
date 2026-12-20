"""Run the nine BP9 treatments with matched streams and a common Earth history."""
from pressure_gate import *
def program():
    b=plan(False)
    h=[]
    for block,j in enumerate((11,25,39)):
        base=b['cells'][j]['label']
        assert base['case']=='broad' and base['filter']==6
        for rule in ('off',)+tuple(RULES):
            for direction in (['axial'] if rule in ('off','sweep','anatomy') else ['axial','rise']):
                name=rule if rule in ('off','sweep','anatomy') else rule+'_'+direction
                lab=base|dict(arm=name,mode=name,policy='sweep' if rule=='off' else rule,direction=direction,mu=1.,
                    block=4200+block,filter=0 if rule=='off' else 6,use='off' if rule=='off' else 'on')
                h.append(dict(label=lab,source=j,cell=len(h)))
    b.update(cells=h,interval=256,rep=1024,width=512,extra=APPEND,counts=TAGS[:4]+['sweep_or_assistance_declined','admitted']+TAGS[6:],
        rechecks=['generation','mechanics_33','anatomy_flag','address','decision','dental_quality_8','full_quality_8','ambiguous'])
    return b
if __name__=='__main__':run_repeat(PRESS,program(),prepare=prep,collector=archive_load,creator=Physical)
