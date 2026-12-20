"""Pin the distribution before testing. The review runner does not rewrite its pins."""
from io_apex import *
import sys
sys.path.insert(0,str(ROOT))
import verify
if __name__=='__main__':
    files=verify.indexed()
    assert sorted(files)==sorted(verify.SCRIPTS)
    put(verify.KITS/'replays.json',{k:sha(v) for k,v in sorted(files.items())})
    print(len(files),'kits pinned')