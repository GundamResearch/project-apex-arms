"""Pack and test the small directional reuse kit."""
from deliver_kit import *
def atlas():
    a=F/'directions'
    items={p.relative_to(a).as_posix():p for p in a.rglob('*') if p.is_file() and p.suffix in ['.csv','.gz','.json','.c','.z']}
    for k in ['atlas_directions','atlas_controls','atlas_people','observed_individuals','run_world']:items[k+'.py']=ROOT/'src'/(k+'.py')
    items['README.md']=ROOT/'docs/Read_the_directions.md'
    items['sources/sources.csv']=INPUT/'sources.csv'
    items['sources/traits.csv']=INPUT/'traits.csv'
    items['sources/references.json']=INPUT/'literature/references.json'
    results=[]
    for fn,m,isolated in [('atlas_directions','adults.csv.gz',True),('atlas_controls','switches.csv.gz',True),('atlas_people','examples.csv',False)]:
        r=run_archive('00F_Directions',dict(items),fn+'.py',mutation=m,isolated=isolated)
        put(TEST/(fn+'.json'),r)
        results.append(r)
    assert len({r['sha'] for r in results})==1
    print('OK',results[0]['sha'])
if __name__=='__main__':atlas()