"""Z14 audit with isolated output for disk diagnostics.
The frozen driver used the old replica.json *output name*. Intercept just that path
so the C14 audit stays intact. No inputs, solver calls or decision rules change.
"""
from pathlib import Path
import sys
import decision14 as z
def audit(n):
    route=z.RES/'disk_recovery'
    old=route/'replica.json'
    memo=old.read_bytes() if old.exists() else None
    original=z.writej
    def write_local(path, obj):
        if Path(path)==old:
            assert obj['group']=='decision'
            path=route/'decision.json'
        return original(path,obj)
    z.writej=write_local
    try:z.audit(n)
    finally:z.writej=original
    assert (old.read_bytes() if old.exists() else None)==memo
    assert z.readj(route/'decision.json')['group']=='decision'
if __name__=='__main__':audit(int(sys.argv[1]))