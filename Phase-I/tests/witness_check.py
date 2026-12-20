"""Run the standalone field audit and keep the regional residuals outside the portable archive."""
import json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(os.getenv('APEX_PUBLIC_TEST',root/'publication'))/'source'))
import witness
result=witness.run(False,6)
(root/'logs/witness.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
