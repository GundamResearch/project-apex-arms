"""AH. Assert that an interrupted course resumes to the same numerical state."""
import unittest
import numpy as np
import horizon as h
from unittest.mock import patch
import tempfile
from pathlib import Path
class TestCheckpoint(unittest.TestCase):
    def test_checkpoint(self):
        orig=h.setup
        def setup(c):
            sim,pre,k,n,ts,rule=orig(c)
            return sim,pre,k,4500,np.array([30,50,100,200,400,700,2300,4500]),rule
        with tempfile.TemporaryDirectory() as root,patch.object(h,'TILES',13),patch.object(h,'setup',setup):
            def where(q):
                t=Path(root)/q
                t.mkdir(exist_ok=True)
                return patch.object(h,'DEST',t)
            with where('single'):
                h.task((0,0))
                a=h.name(0,0)[0]
                self.assertEqual(h.get(h.name(0,0)[1])['through'],13)
            with where('continued'):
                old=h.save
                def pause(*args):
                    old(*args)
                    if args[-1]['through']==12:raise EOFError
                with patch.object(h,'save',pause):
                    with self.assertRaises(EOFError):h.task((0,0))
                self.assertEqual(h.get(h.name(0,0)[1])['through'],12)
                h.task((0,0))
                with np.load(a) as x,np.load(h.name(0,0)[0]) as y:
                    for k in x.files:np.testing.assert_array_equal(x[k],y[k])
                    self.assertEqual(x['block'][:,0].sum(),58500)
                    self.assertEqual(x['block'][:,1].sum(),60+x['totals'][:,13].sum()-len(x['bodies']))
                    self.assertEqual(x['head'][2,1],x['history'][0,2,1])
                    self.assertEqual(x['head'][2,0],x['history'][0,2,0])
if __name__=='__main__':unittest.main()
