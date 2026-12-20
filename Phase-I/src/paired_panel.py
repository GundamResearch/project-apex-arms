"""Package the 672 solved cross-comparisons into a portable, editable offline viewer."""
from common import *
import paired_loads as cap,paired_segments as ps
from collections import defaultdict
def export():
    path=cap.DIR
    data=defaultdict(dict);boards={};areas=[]
    for r in readtab(path/'hybrids.csv'):
        key=r['case']+'_'+r['law']+'_'+r['section']
        for k in ['peak','stress','area_mm2','force_N','Mx_Nm','My_Nm']:r[k]=float(r[k])
        r['step']=int(r['step'])
        data[key][r['state']]=r
    assert len(data)==84 and all(len(v)==8 for v in data.values())
    for b in ps.BODIES:
        p=cap.source('P05',b,'box')
        xml=cap.ET.fromstring(cap.gzip.decompress(p.read_bytes()))
        for n in readj(ps.DATA/'summary.json')['order']:
            _,(mask,pitch,ctr)=cap.matrix(xml,n)
            scale=np.sqrt(mask.sum()*pitch.prod())
            y,x=np.where(mask)
            board=dict(nx=mask.shape[1],cx=ctr[0],cy=ctr[1],dx=pitch[0]/scale,dy=pitch[1]/scale,occupied=np.flatnonzero(mask).tolist())
            boards[b+'_'+n]=board
    for row in data.values():
        for q in row.values():
            d=boards[q['shape']+'_'+q['shaft']];ids=np.array(d['occupied']);w=d['nx']
            scale=q['area_mm2']**.5
            reach=np.array([(ids%w+.5-d['cx'])*d['dx'],(ids//w+.5-d['cy'])*d['dy']])*scale
            areas.append(max(abs(reach[0]).max()+scale*d['dx']/2,abs(reach[1]).max()+scale*d['dy']/2))
    result=dict(data=data,boards=boards,extent=10*np.ceil(max(areas)/10))
    template=(ROOT/'src/exchange_template.html').read_text('utf8')
    payload=json.dumps(result,ensure_ascii=False,default=pyval,separators=(',',':'),allow_nan=False)
    assert '</script' not in payload and template.count('%%DATA%%')==1
    dest=LAB/'exchange.html'
    dest.write_text(template.replace('%%DATA%%',payload),'utf8')
    proof=dict(rows=sum(len(q)for q in data.values()),masks=len(boards),sha=sha(dest),n=dest.stat().st_size,extent=result['extent'])
    writej(path/'viewer.json',proof)
    print(proof)
if __name__=='__main__':export()
