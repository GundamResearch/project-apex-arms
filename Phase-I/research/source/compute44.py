"""Machine-readable accounting. Different units stay in different tables."""
from pathlib import Path
import csv,json,hashlib
B=Path(__file__).resolve().parents[1]
D=B/'data';ROOT=B.parent
load=lambda p:json.loads(p.read_text('utf-8-sig'))
def read(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def write(name,rows):
    with (D/('44_'+name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def total(rows,key):return sum(int(float(r[key]))for r in rows)
def main():
    old=load(ROOT/'publication/data/Registry.json')['totals']
    lines=[dict(source='Registry.json',kind='earlier phases',integrations=old['integrations'],steps=old['steps'],diagnostics=old['diagnostic'])]
    for i in ('24','24b','25','27','30','31','33','40','46','47','48'):
        f={'24b':'24b_runs.csv','30':'30_diagnostics.csv'}.get(i,'live'+i+'/runs.csv')
        r=read(D/f);n=len(r);s=total(r,'steps')
        assert len({k['trial']for k in r})==n
        if '/'in f:
            j=load(D/('live'+i)/'lock.json')['jobs']
            assert len(j)==n and {k['trial']for k in j}=={k['trial']for k in r}
        lines.append(dict(source=f.replace('live','').replace('/','_'),kind='diagnostic'if i=='30'else 'motion',
           integrations=n,steps=s,diagnostics=n if i=='30'else 0))
    write('integrations',lines)
    fits=[];seen=set()
    for tag in ('22_sweep1','22_sweep2','25_sweep','27_sweep','30_sweep','30_duty','31_sweep','31b_sweep'):
        r=read(D/(tag+'.csv'));v={z['id']for z in r}
        assert len(v)==len(r) and not seen&v
        if tag=='30_sweep':
            pilots=read(D/'30_pilot.csv')
            assert {x['id']for x in pilots}.issubset(v)
        seen.update(v);fits.append(dict(source=tag+'.csv',searches=len(r),calls=total(r,'calls')))
    write('fits',fits)
    costs=[]
    for path in sorted(D.glob('*cost.csv')):
        r=read(path)
        if not r or 'visits'not in r[0] or 'pruned'not in r[0]:continue
        if int(path.name[:2])<29:continue
        if not path.name.startswith(('29_','33_','34_','35_','36_','37_','39_','40_','41_','42_','45_','46_','47_','48_')):continue
        direct=total(r,'direct');pruned=total(r,'pruned')
        pairs=sum(int(v['histories'])*int(v['steps'])for v in r)
        assert pairs==direct+pruned,path
        costs.append(dict(source=path.name,batches=len(r),time_samples=pairs,direct=direct,pruned=pruned,
            evaluations=total(r,'visits'),cpu_fields=total(r,'cpu_fields'),max_MPa=max(float(v['err'])for v in r),
            cuda_ms=sum(float(v['gpu_ms'])for v in r),elapsed_s=sum(float(v['wall_s'])for v in r)))
    write('fields',costs)
    monitors=[]
    for name in ['33_motion','40_motion','34_mesh_f','34_mesh_e','34_33_f','35_33','39_twist','41_location','42_windows','46_motion','47_motion','48_motion']:
        z=load(ROOT/('logs/'+name+'-telemetry.json'))
        for stage,q in z.items():
            row=dict(task=name,stage=stage,samples=q['samples'])
            for j,k in [('process_active_cores','median'),('host_cpu_pct','median'),('process_rss_MiB','max'),
                    ('available_RAM_MiB','min'),('gpu_pct','max'),('vram_all_MiB','max'),('gpu_W','max'),('gpu_C','max')]:
                row[j+'_'+k]=q[j][k]
            monitors.append(row)
    write('hardware',monitors)
    s=dict(**{k:total(lines,k)for k in ['integrations','steps','diagnostics']},searches=len(seen),calls=total(fits,'calls'),
         field_tables=len(costs),**{k:total(costs,k)for k in ['time_samples','direct','pruned','evaluations','cpu_fields']},max_MPa=max(q['max_MPa']for q in costs))
    print(s)
    assert s['integrations']==74157 and s['steps']==5424402928+sum(total(read(D/('live'+str(n))/'runs.csv'),'steps')for n in (46,47,48))
    (D/'44_summary.json').write_text(json.dumps(s,indent=2)+'\n','utf8')
if __name__=='__main__':main()
