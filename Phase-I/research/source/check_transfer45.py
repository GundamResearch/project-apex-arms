"""Check the 45 hold-out selection and identify the change of load-bearing region."""
from check_forces import *
def save45(key,y):
    if '--build'in sys.argv and BASE.name=='research':write(key,y)
    else:
        ref=list(read(key));require(len(ref)==len(y),'sizes '+key)
        for old,new in zip(ref,y):
            for k,x in new.items():
                if type(x)==float:same(x,old[k],k)
                else:require(str(x)==old[k],k)
def results():
    groups=defaultdict(list);n=0
    for key in ('train','hold','own'):
        for q in read('40_peaks.csv'if key=='own'else'45_'+key+'_peaks.csv'):
            a,b,c,l,k=q['arm'],q['body'],q['case'],q['law'],int(q['alpha'])
            if a not in 'KV'or int(q.get('window',2))!=2:continue
            if key!='own':require((int(q['block'])>=5)==(key=='hold'),'internal partition')
            val=stress(q,'d');n+=1
            groups['own'if key=='own'else 'S15',a,b,c,k,q['region'],l].append(val)
    require(all(len(y)==2 for y in groups.values()),'limbs')
    def cells(mode,a,b,c,k=1):return [max(groups[mode,a,b,c,k,j,l])for j,l in CELLS]
    pairs=sorted({k[3]for k in groups})
    require(len(pairs)==32,'settings')
    opts={}
    for q in read('45_train.csv'):
        body=q['body']
        v={a:max(m/n for c in pairs if int(c[1:])<=8 for m,n in zip(cells('S15',a,body,c),cells('S15',a,'S15',c)))for a in 'KV'}
        for a in 'KV':same(q[a],v[a],'worst by drive')
        worst=max(v.values());same(q['worst'],worst,'worst ratio')
        if q['eligible']=='1':opts[body]=worst
    chosen=json.loads((DATA/'45_choice.json').read_text('utf-8-sig'))['winner']
    require(len(opts)==9 and chosen==min(opts,key=opts.get),'selection')
    rows=[];out=[]
    for mode,a,b in itertools.product(('S15','own'),'KV',('S15','F27','X31',chosen)):
        if b==chosen and mode=='own':continue
        group=[]
        for c in pairs:
            base=cells(mode,a,'S15',c)
            ref=cells('own',a,'S15',c)
            for x,y in zip(base,ref):same(x,y,'reference replay')
            v=cells(mode,a,b,c)
            off=cells(mode,a,b,c,0)if b in ('F27','X31')or (mode=='S15'and b=='S15')else []
            r=dict(source=mode,arm=a,body=b,case=c,hold=int(int(c[1:])>8),
              controlling='thigh'if max(v[:2])>max(v[2:])else 'shank',total=max(v),thigh_peak=max(v[:2]),shank_peak=max(v[2:]),
              change=max(v)-max(off)if off else '',thigh_delta=max(v[:2])-max(off[:2])if off else '',shank_delta=max(v[2:])-max(off[2:])if off else '',
              **metrics(base,v))
            rows.append(r);group.append(r)
        out.append(dict(source=mode,arm=a,body=b,n=len(group),control_thigh=sum(q['controlling']=='thigh'for q in group),
           four_lower=sum(q['lower']for q in group),all_thigh=sum(q['thigh']<1 for q in group),all_shank=sum(q['shank']<1 for q in group),
           hold_lower=sum(q['lower']for q in group if q['hold']),worst=max(q['worst']for q in group),
           m_thigh=median(r['thigh']for r in group),m_shank=median(r['shank']for r in group),
           **{k:median(r[k]for r in group)if off else ''for k in ('change','thigh_delta','shank_delta')},
           reduced=sum(r['change']<0 for r in group)if off else '',thigh_reduced=sum(r['thigh_delta']<0 for r in group)if off else ''))
    save45('45_cases.csv',rows);save45('45_summary.csv',out)
    print('PASS. Chosen',chosen,'peak tensors',n,'summary rows',len(out))
if __name__=='__main__':results()
