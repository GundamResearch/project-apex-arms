"""Two additional social figures. Regenerated from the same released records."""
from press import *
import numpy as np,pandas as pd
M=ROOT/'media';P=Path(os.environ['APEX_LIB'])/'Portraits'
D=OUT/'release'
def base(txt,lead,body):
    c=Chart(1080,lead,1920)
    c.rect(0,0,1920,1080,'#f8faf6')
    c.text(90,79,'PROJECT APEX    II',29,TEAL,700)
    c.text(1825,79,txt,26,MUTE,500,'end')
    c.text(86,207,lead,80,NAV,400,font='Constantia, Georgia')
    c.text(90,287,body,36,NAV)
    return c
def one():
    g=pd.read_csv(OUT/'ecosystem/validation/extinction.csv')
    r=g.query("target=='sp' and guild=='focal'").iloc[0]
    n,x,y,m=map(int,[r.n,r.reference,r.other,r.mismatch])
    assert (n,x,y,m)==(4096,412,415,109)
    both=(x+y-m)//2
    assert x+y-2*both==m
    c=base('METHODS    /    NUMERICAL PRECISION','Three extra losses. 109 different fates.',
       'We repeated the same 4,096 simulated histories using two numerical precisions.')
    xs=(535,845);ys=(541,754)
    c.text(690,390,'Single precision  /  FP32',32,NAV,700,'middle')
    for i,h in enumerate(['Retained','Lost']):
        c.text(xs[i],457,h,29,MUTE,500,'middle')
        c.text(358,ys[i]+86,h,30,MUTE,500,'end')
    c.text(137,679,'Double precision  /  FP64',31,NAV,700,'middle',rot=-90)
    for i,(v,col) in enumerate([(n-x-y+both,'#dae9e2'),(y-both,RUST),(x-both,RUST), (both,'#dae9e2')]):
        u=xs[i%2];w=ys[i//2]
        c.rect(u-150,w-57,300,202,col,r=8)
        c.text(u,w+73,f'{v:,}',78,'#ffffff' if col==RUST else NAV,500,'middle',font='Constantia, Georgia')
    c.line(1102,390,1102,903,LIGHT,3)
    for j,(tag,text) in enumerate([('Lost in FP64',str(x)),('Lost in FP32',str(y)),('Different outcomes',str(m))]):
        h=410+j*178
        c.text(1201,h,tag,31,MUTE,700)
        c.text(1199,h+100,text,85,TEAL if j!=2 else RUST,500,font='Constantia, Georgia')
    c.text(90,1026,'Retention means at least one focal recruit at the endpoint. The ecological study uses double precision.',28,MUTE)
    return c
def two():
    x=pd.read_csv(D/'synthesis/profiles.csv').set_index('rep')
    b=pd.read_csv(D/'portraits/profiles.csv').set_index('sample')
    assert int(x.recruits.eq(0).sum())==2 and int(round(x.loc[61,'strong_arm']*x.loc[61,'adults']))==121
    c=base('BK 587    /    FOUR SELECTED RUNS','One environment. One rare exception.',
       'Scarce food and a stable route. One of 128 histories met all three arm cutoffs and retained recruits.')
    titles=['First history','Joint increase','Shortest mean','Fastest update']
    for i,k in enumerate([0,61,73,50]):
        key=f'P{k:03d}'
        xc=90+441*i
        col=TEAL if i==1 else NAV
        c.rect(xc,370,419,309,col,r=5)
        c.text(xc+25,432,key,25,'white',700)
        c.text(xc+393,432,f'{b.loc[key,"kg"]/1000:.2f} t',25,'white',500,'end')
        c.image(P/(key+'.png'),xc+7,452,405,162)
        c.text(xc+210,644,titles[i],26,'white',500,'middle')
        c.text(xc+210,771,f'{x.loc[k,"L"]:.3f} ×',58,col,500,'middle',font='Constantia, Georgia')
        c.text(xc+210,832,'Mean relative arm length',26,MUTE,400,'middle')
    c.line(90,886,1830,886,LIGHT,2)
    c.text(90,952,'In run 61, 121 of 207 adults exceeded the thresholds for length, muscle area and grip.',34,NAV,700)
    c.text(90,1020,'Solids encode one adult’s segment masses and inertias per run. The ratios below them are means for each run.',27,MUTE)
    return c
def make():
    a=Launch()
    try:
        p=a.tab(1920,1080)
        for key,c in [('Exception',two()),('Precision',one())]:
            p.set_content('<!doctype html><meta charset="utf-8"><style>body{margin:0}svg{display:block}</style>'+str(c))
            p.evaluate('document.fonts.ready')
            bad=p.evaluate("""()=>[...document.querySelectorAll('text')].map(t=>[t.textContent,t.getBoundingClientRect()]).filter(([s,r])=>r.left<30||r.right>1890||r.top<10||r.bottom>1060).map(([s,r])=>[s,r.right])""")
            print(key,bad)
            assert not bad and not a.alarms
            p.screenshot(path=M/(key+'.png'))
    finally:a.close()
if __name__=='__main__':make()