"""Export every retained node trial as numerical data and native-vs-retry provenance."""
from common import *
from integrated_data import records,pack,refresh
import foot_nodes as fn
from concurrent.futures import ThreadPoolExecutor
A='solver_review/analysis/'
def stream(path):
    with np.load(RES/path)as z:
        q=z['trunk'] if 'trunk'in z else z['states'][:,list(z['bodies']).index('Trunk'),:7]
        a=np.column_stack([z['time'],z['stress'].max(1),q[:,:3],z['grf'][:,[2,7]].sum(1)])
        assert np.isfinite(a).all() and a.shape[1]==6
        return a
def main():
    rows=records(A+'nodes_rows.csv')
    unique=list(dict.fromkeys(v['trace']for v in rows))
    assert len(unique)==871 and len(rows)==1540
    parts={};N=0;buf=[];delta=np.zeros(6)
    with ThreadPoolExecutor(6)as pool:
        for path,a in zip(unique,pool.map(stream,unique)):
            parts[path]=(N,len(a));N+=len(a)
            b=a.astype('f4');buf.append(b)
            delta=np.maximum(delta,abs(a-b).max(0))
    for v in rows:
        v['start'],v['len']=parts[v['trace']]
        v.pop('xml')
    nodes={}
    for a in fn.ARMS:
        pts=[]
        for cell in fn.PAT.findall(fn.transform(raw_gait().read_bytes(),a)):
            d=fn.geom(cell)
            if not d['ID'].startswith('Right'):continue
            pt=fn.value(d['Position'])*1.e3
            pts.append([int(d['ID'][-9]),int(d['ID'][-1]),*pt.tolist(),float(d['SpringConstant'])/1.e6])
        nodes[a]=pts
    review=readj(RES/'solver_review/nodes_independent.json')
    info=dict(runs=rows,points=nodes,models=readj(RES/'multirate/protocol.json')['specimens'],groups=records(A+'nodes_groups.csv'),
       pairs=records(A+'nodes_summary.csv'),audit=review,total=N,curves=len(buf),error=delta.tolist())
    rec=pack('panel_nodes',{'samples':np.vstack(buf)},info)
    writej(RES/'foot_nodes/lab.json',dict(**rec,frames=N,curves=len(buf),error=delta))
    refresh();print('frames',N,'delta',delta,flush=True)
if __name__=='__main__':main()
