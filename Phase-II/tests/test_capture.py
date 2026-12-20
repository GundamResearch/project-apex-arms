import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from capture import Lens,model,Trial,table,trip,COLUMNS,M0,at_reference
from field import V,field
from selection import course
class Capture(unittest.TestCase):
    def test_shift(self):
        c=Trial(style='log')
        for a in [0.,.93255,-.6]:
            lens=Lens(a,'all'); q,meta,*_=model(c,lens)
            m=q.m;w=m.w
            x=np.zeros(1)
            import mechanics
            d=m.m.d.copy()
            # Continuous DEFENCE=.30. Verify the scaled window at the reference.
            m.m.d[:]=.3
            r=table(m,x,x,x,mechanics.metrics(x,x,x),lens)
            m.m.d[:]=d
            np.testing.assert_allclose(r[0,:,0]/w.attack,V(m.m.masses,a),rtol=1.e-12)
            assert abs(meta['actual']-meta['available'])<1.e-12
    def test_reference_shapes(self):
        c=Trial(style='ends')
        for lens in (Lens(0,'raw',.1),Lens(ratio=True),Lens(coupling=1.5),Lens(angle=False),Lens(head=False)):
            q,_,*_=model(c,lens)
            a,b,u=at_reference(q.m,lens)
            np.testing.assert_allclose(a,b,atol=1.e-13)
    def test_copy_J(self):
        c=Trial(duration=70);seed=831365373
        values=dict(zip(COLUMNS,trip(c,Lens(),seed,7,9)))
        p,a,b=course(c,seed,(7,9),['return','stay'])
        assert p['N_pre']==values['start']
        for prefix,item in zip(('on_','off_'),a):
            assert item['N']==values[prefix+'N']
            assert item['a_x']==values[prefix+'a_x']
        for r in b:
            k='on_' if r['branch']=='selected' else 'off_'
            assert r['post_N']==values[k+('back' if r['arm']=='return' else 'stay')]
    def test_fields(self):
        import tempfile,field as field_module
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp,patch.object(field_module,'D',Path(tmp)):
            f=field()
        assert len(f)==199 and f.source_row.nunique()==57
        assert f.groupby('name').kg.first().tolist()==[65.,51.,199.,63.,27.]

if __name__=='__main__':unittest.main()