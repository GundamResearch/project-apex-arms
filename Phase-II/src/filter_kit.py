"""Vectorized independent check of the Gray-code enumeration, then an isolated repack test."""
from io_apex import *
import sys,os,tempfile,subprocess,zipfile
import pandas as pd,numpy as np
A=OUT/'cranial/indent'
S=INPUT/'cranial/indent'
def verify():
    q=get(A/'enumeration.json');raw=get(A/'raw_precision.json')
    z=pd.read_csv(A/'trials.csv').iloc[:17]
    x=z.thickness.to_numpy();y=z.peak.to_numpy()
    b=((np.arange(1,131072)[:,None]>>np.arange(17))&1).astype('f8')
    n=b.sum(1);X=b@x;Y=b@y
    w=n*(b@(x*x))-X*X;m=n*(b@(x*y))-X*Y;sy=n*(b@(y*y))-Y**2
    j=np.flatnonzero((n>=2)&(w>1.e-8))
    assert len(j)==131053
    slope=m[j]/w[j];intercept=(Y[j]-slope*X[j])/n[j];fit=m[j]**2/(w[j]*sy[j])
    for name,p,a,r2 in [('full',637.41,860.62,.5361),('fracture_excluded',628.48,555.72,.6346)]:
        sub=j[(abs(slope-p)<=.005)&(abs(intercept-a)<=.005)&(abs(fit-r2)<=.00005)]
        assert len(sub)==1
        assert [(np.flatnonzero(b[sub[0]])+1).tolist()]==q['counts'][name]['triple']==raw['counts'][name]['triple']
    tests=pd.read_csv(A/'fits.csv')
    for v,r in zip(tests.itertuples(),q['cases']):
        np.testing.assert_allclose([v.slope,v.intercept,v.r2],[r['slope'],r['intercept'],r['r2']],rtol=1.e-12)
    print('independent',len(j))
def make():
    verify()
    f=ROOT/'reproduction/03B_TrialFilters.zip'
    copies=['peterson2021.xml','peerj-09-11450-s001.xlsx','peerj-09-11450-g006.jpg']
    output=['raw_precision.json','enumeration.json']
    files={k:S/k for k in copies}|{'subset_replay.py':ROOT/'src/subset_replay.py','README.md':ROOT/'paper/filters.md'}
    with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k,v in files.items():z.write(v,k)
        for k in output:z.write(A/k,'reference/'+k)
    with tempfile.TemporaryDirectory(prefix='filters ') as temp:
        t=Path(temp)
        with zipfile.ZipFile(f) as z:
            assert not z.testzip();z.extractall(t)
        h=subprocess.run([sys.executable,'-I','-B',str(t/'subset_replay.py')],cwd=t,capture_output=True,timeout=45)
        assert h.returncode==0,h.stderr
        for k in output:assert sha(t/'check'/k)==sha(t/'reference'/k)
    result=dict(file=f.name,bytes=f.stat().st_size,sha=sha(f),matches=2,alternative='binary matrix')
    print(result);put(A/'verification.json',result)
if __name__=='__main__':make()
