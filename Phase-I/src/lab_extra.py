"""Pack additional fixed comparisons and independent jaw calibration into the offline UI."""
import jaw_audit as jaw
from lab_data import *
import shutil
def main():
    out={}
    an=registry()[0]
    geom={k:jaw.geometry(np.array(v['a'])) for k,v in an.items()}
    out['jaw']=dict(geometry=geom,L=jaw.L,T=jaw.T,r=jaw.r,arm=jaw.R0,labels=[r['name'] for r in jaw.rows],
             scenarios=readtab(jaw.OUT/'sensitivity.csv'))
    out['disk']=readtab(RES/'disk_contact/paired.csv')
    out['control']=sum((readtab(RES/d/'pairs.csv') for d in ['controllers','concept_controls']),[])
    out['filter']=readtab(RES/'filter_audit/combined.csv')
    out['sizes']=readtab(RES/'size_trials/pairs.csv')
    out['slip']=readtab(RES/'disk_contact/friction.csv')
    out['rechecks']=readj(RES/'disk_contact/independent.json')
    target=AS/'extra.js'
    target.write_text('window.APEX.extra='+slim(out)+';','utf8')
    files=[dict(path=v.name,bytes=v.stat().st_size,sha256=sha(v)) for v in sorted(AS.glob('*.js'))]
    audit=readj(RES/'lab_data.json');audit.update(files=files,payload=sum(f['bytes'] for f in files))
    writej(RES/'lab_data.json',audit)
    print('extra bytes',target.stat().st_size,'total',audit['payload'])
if __name__=='__main__':main()