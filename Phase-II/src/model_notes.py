"""Write provenance beside the two scene files. Does not edit geometry."""
from io_apex import *
import math
L=Path(os.environ['APEX_LIB'])
def notes(tag,filename):
    a=L/tag
    is_atlas=tag=='Atlas'
    data=get(a/'Measurements.json')
    n=len(data['members'])
    checks=[get(a/('check_'+f+'.json')) for f in ('blend','glb')]
    assert len(data['members'])==(4 if is_atlas else 6)
    assert all(c['parts']==n*25 and c['kg']==0 for c in checks)
    desc='''The three settings have the same within-life change of route. Both prey guilds and both predators can evolve. B332 uses the standard resource schedule, B672 the scarce schedule and B1012 delayed maturation. Among twelve settings we chose the one nearest their coordinate-wise median after scaling 26 coordinates by their allowed ranges. Within each setting, we selected a recruiting history close to its setting mean and the adult closest to that history mean. Other choices of reference set can select another centre. See 00F_Directions.zip and the eight-page Directions paper.''' if is_atlas else '''The five histories belong to a single setting, BK 587. The examples illustrate variation. They were chosen after inspecting the results. Each recorded adult lies near the coordinate-wise median of its own history under the stated selection rule. P048 is the last exposed individual before the focal population disappeared. It produced no recruits. See 00B_RerunWorlds.zip and the supplementary profiles.'''
    rows=['| Sample | History | Step | Region | Slot | Tonnes | Relative L | Absolute |','|---|---:|---:|---|---:|---:|---:|---:|']
    for q in data['members']:
        m=q['metrics'];k=q['sample']
        shown=' | '.join('—' if q[f] is None else str(q[f]) for f in ('rep','step','region','slot'))
        rows.append(f"| {k} | {shown} | {m['kg']/1000:.3f} | {m['arm_ratio']:.4f} | {m['absolute_ratio']:.4f} |")
    table='\n'.join(rows)
    data_note='同一环境下的五条模拟记录，其中 P048 为第 23 次暴露时最后一个成体，之后没有后代。五个个体仅用于展示差异。' if not is_atlas else '三个共同演化情景分别采用通常资源、稀缺资源和推迟成熟，个体来自各自情景中选出的单次历史。情景 332 的群体平均绝对臂长更长，所画个体却比祖先短。'
    ref='atlas_bodies' if is_atlas else 'portrait_records'
    text=f"""# PROJECT APEX II · {filename}

The coloured solids match the assigned mass distribution of named adult records. Each orange pair identifies forelimb components. The ellipsoids describe segment inertia. They cannot establish skin shape, joint coverage, plumage or a particular posture in life. The reference is derived from a published reconstruction of BHI 3033 with inferred forelimbs.

{desc}

{table}

**These are individual measurements.** Relative length L is exp(arm). The absolute length ratio is exp(arm + mass / 3) with mass measured as a log ratio. Each is divided by its own ancestral reference. History and slot are zero-based. Exposures start at one. The adult census precedes feeding and recruitment.

## Editing and checks

- Open {filename}.blend in Blender. Each collection is one adult with a display offset. Use the collection property Grid offset (m) to undo the spacing. The scientific frame is right handed with the origin at the hip, +x forward, +y left and +z up. Lengths are in metres. Object properties include model mass in kg. The GLB is an exchange copy. No external textures are required.
- Measurements.json contains the archived input to this scene. The browser reads measurements.js. In the master project src/{ref}.py and src/anatomy.py connect the observations to the solids. The two files in this folder need no paths from the original machine.
- To rebuild, first make a working copy of this folder. Run blender --background --factory-startup --python-exit-code 1 --python build.py in that copy. It writes the scene, exchange model, checks and previews there. Append -- verify to reopen the scene and the exported GLB and repeat the geometric tests. A verifier run rewrites its two JSON receipts.
- Reopening both formats yielded {n*25} solids in each. Maximum centre displacement was {max(c['maximum_position_m'] for c in checks):.3g} m. Maximum matrix element error in the squared axes was {max(c['maximum_matrix_m2'] for c in checks):.3g} m². Recorded mass metadata agreed at output precision. See check_blend.json and check_glb.json.

## Credit

APEX parametric solids, computed from archived simulations with OpenAI Codex assistance. The reference body is adapted from Sellers et al., 2017, PeerJ 5:e3420, https://doi.org/10.7717/peerj.3420 and https://doi.org/10.6084/m9.figshare.4700275.v1 under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes include reference frames, segmentation, scaling, altered mass distribution, an inertia representation and colours. See ../LICENSE.md for the credit and changes to the separate reconstructed skeleton. No blanket grant is made for other study materials.

## 中文

{data_note} 每个个体由 25 个惯量等效体组成。橙色为前肢。表格中的吨位、相对臂长和绝对臂长比均属于该个体。可在 Blender 中编辑各段，网格偏移只用于排版。复用时请保留署名、许可和改动说明。文件夹中的场景、交换格式、预览、测量表和生成脚本应一起保存。
"""
    (a/'README.md').write_text(text,encoding='utf8')
    print(tag,n,len(text))
if __name__=='__main__':
    notes('Atlas','Body atlas')
    notes('Portraits','Six bodies')
