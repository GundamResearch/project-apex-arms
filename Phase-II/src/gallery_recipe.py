"""Anchors displayed in the ancestry view must belong to the actual 28-character run."""
from gallery_planet import *
from gallery_lineage import SHOW
def run():
    table=pd.read_csv(SHOW/'subjects.csv')
    recipe=None
    for r in table.itertuples():
        f=SHOW/(r.case+'.npz')
        assert sha(f)==json.loads(f.with_suffix('.json').read_text(encoding='utf8'))['sha']
        with np.load(f) as z:
            a=z['recipe'][0]
            assert (a[:,1]<=a[:,0]).all() and (a[:,0]<=a[:,2]).all()
            if recipe is None:recipe=a.copy()
            np.testing.assert_array_equal(recipe,a)
            x=z['genome']
            assert x.shape[1]==28
            assert (x>=a[:,1]-1.e-8).all() and (x<=a[:,2]+1.e-8).all()
            assert np.isfinite(z['body']).all()
    print(save_js(DATA/'recipe.js','APX_FOCAL',dict(rows=recipe.tolist(),source='CC2 stress, focal population',columns=['root','minimum','maximum','mutation_scale'],cases=len(table))))
if __name__=='__main__':run()
