"""Machine-readable specimen files. Keep analytic tensors and actual solver results separate."""
from common import *
import lab_data as lab, design as des,final_cross as final,morph
from integrated_data import records
OUT=ROOT/'reports/档案';OUT.mkdir(exist_ok=True,parents=True)
def main():
    pool=readj(RES/'factorial/protocol.json')['design']
    tc=readj(RES/'trichannel/verification/protocol.json')['choices']
    members,chart=final.panel()
    a,tags=lab.ids()
    assert len(set(tags))==49153
    keys={k:i for i,k in enumerate(tags)}
    samples={k:(a[:,keys[k]],{})for k in lab.EXAMPLES}
    values=dict(pool);values.update(tc);values.update(members);values.update(samples)
    variables=[q['name']for q in readtab(IN/'variables.csv')]
    root='solver_review/analysis/'
    matches=records(root+'joint.csv')
    heads={r['key']:r for r in records('final_cross/heads.csv')}
    roles={v['key']:v for v in records('final_cross/aliases.csv')}
    groups=[dict(study=st,**r)for st in ['joint_check','respace_holdout'] for r in records(root+st+'_cells.csv')]
    data=[];sums=[];parts=[];params=[];allrows=[]
    for k,(x,opt) in values.items():
        x=np.asarray(x,dtype='f8')
        q=lab.evaluate(x,detail=True);g=q['shape'];r=morph.scalar_rig(x)
        M=r['part_mass'];D=r['part_pos'];mean=M@D/M.sum()
        inertia=sum((np.trace(c+np.outer(p-mean,p-mean))*np.eye(3)-(c+np.outer(p-mean,p-mean)))*w for p,c,w in zip(D,r['part_C'],M))
        err=float(abs(inertia-r['full_I']).max())
        assert abs(M.sum()-q['mass'])<1e-7 and abs(mean-r['cm']).max()<1e-8 and err<1.e-7 and np.linalg.eigvalsh(inertia).min()>0
        assert abs(q['yaw']-inertia[2,2])<1.e-7
        u=x[0]**3;muscle=np.asarray(g['muscle_ratio'])*des.U*u
        bone=np.asarray(g['bone_ratio'])*des.K*u;remaining=des.P*u
        assert abs(muscle.sum()-des.U.sum()*u)<1.e-8 and abs(bone.sum()-des.K.sum()*u)<1.e-8
        assert np.allclose(muscle+bone+remaining,np.array(g['group_kg'])*u,rtol=1.e-10,atol=1.e-10)
        balance=[]
        for j,group in enumerate(des.GNAME):
            v=dict(id=k,region=group,muscle_kg=muscle[j],mineral_kg=bone[j],residual_kg=remaining[j],kg=(muscle+bone+remaining)[j])
            balance.append(v);parts.append(v)
        ratios=dict(zip(variables,x));params.append(dict(id=k,**ratios))
        line=dict(id=k,scale=x[0],mass_kg=q['mass'],muscle_kg=muscle.sum(),mineral_kg=bone.sum(),passive_kg=remaining.sum(),
            length_m=q['length'],reach_m=q['reach'],hip_height_m=q['hip'],com_x=mean[0],com_y=mean[1],com_z=mean[2],
            Ixx=inertia[0,0],Iyy=inertia[1,1],Izz=inertia[2,2],max_tensor_error=err,
            proxy_accel_m_s2=q['accel'],proxy_brake_m_s2=q['brake'],proxy_turn90_s=q['turn90'],proxy_lat_m_s2=q['lat'],proxy_foot_kPa=q['foot_kpa'],
            proxy_M5_N=q['bite'],proxy_cost=q['cost'],proxy_margin=q['margin'],proxy_neck=q['neck'],proxy_approx_feasibility=q['feasible'])
        rows=[v for v in matches if v['key']==k]
        hd=heads.get(k.split('-')[-1])if k not in samples else None
        summary=dict(summary=line,variables=ratios,budget=balance,options=opt,analytic=dict(I_kg_m2=inertia,
           piece_name=[v['name']for v in morph.PARTS],piece_mass_kg=M,piece_xyz_m=D,piece_cov_m2=r['part_C'],body_name=morph.BODY,
           body_mass_kg=r['M'],body_xyz_m=r['P'],body_I_kg_m2=r['I'],attachments_m=r['pivots']),jaw=hd,
           nominal=rows,held_out=[v for v in groups if v['key']==k],xml_trial=roles.get(k))
        if k in samples:summary['dynamic_row']=keys[k]
        if k in members:assert len(rows)==4
        data.append(summary);sums.append(line)
    meta=dict(frame='Anatomical bind pose, hip origin, x forward, z up. Both sides included. SI.',
      model='25 affine components aggregated to 21. Analytic inertia before condition-specific hollow-section redistribution.',
      budgets='Aggregate accounting assumptions. Mineral is the effective skeletal allocation, not a direct ash mass.',
      proxy='Fast surrogate from model.py. Proxy terms do not incorporate bitmap masks. Use nominal and held_out for forward trials.',
      jaw='26 cm gape, 8% imposed load, reduced jaw model. M5_speed_kN at 1 m/s. Values are conditional.',
      caveat='Empty validation arrays mean missing or different tests. Repeated leg XML and dental scores are not independent.',
      coordinate='COM vertical positions in this file are relative to hip. Predicted hip height is separately listed.',
      sources=['data/inputs/variables.csv','results/factorial/protocol.json','results/trichannel/verification/protocol.json',
          'results/final_cross/protocol.json','results/solver_review/analysis','results/qualified/pool.npz','src/model.py','src/morph.py'])
    writej(OUT/'specimens.json',dict(metadata=meta,profiles=data))
    for f,r in [('overview',sums),('budgets',parts),('parameters',params)]:table(OUT/(f+'.csv'),r)
    report=dict(count=len(data),tensors=len(data)*25,max_tensor_discrepancy_kg_m2=max(v['max_tensor_error']for v in sums),
         cases=len(matches),rows=len(parts),head_forms=len(heads),trial_cases=len(roles),focused=lab.EXAMPLES)
    writej(LOG/'specimen_profiles.json',report)
    print(report)
if __name__=='__main__':main()
