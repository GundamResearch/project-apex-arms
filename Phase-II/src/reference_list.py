"""Regenerate the bibliographic metadata cache from official DOI endpoints.
No journal PDFs or credentials are needed. The released reference list is static.
"""
from io_apex import *
from concurrent.futures import ThreadPoolExecutor
import time,requests,re,html,sys
S=INPUT/'literature'
KEYS={
 'indent':'10.7717/peerj.11450','embed':'10.7717/peerj.20796',
 'piranha':'10.1007/s00114-026-02071-w','piranhaData':'10.6084/m9.figshare.30842984.v2',
 'bfmodel':'10.1098/rsbl.2012.0056','bfcorr':'10.1098/rsbl.2018.0160','bfmuscle':'10.1111/joa.12874',
 'intervals':'10.1109/TC.2017.2690633','grip':'10.1007/BF00238156','robot':'10.1007/s10514-011-9243-2',
 'sideinfo':'10.1109/TIT.1976.1055607',
 'articular':'10.1038/s41467-024-44832-z','mononykus':'10.7717/peerj.16605','allosaurus':'10.1080/08912963.2024.2403599',
 'wilson':'10.1038/nature25479','acara_path':'10.1016/j.anbehav.2025.123170',
 'acara':'10.1073/pnas.2117858119',
 'inventory':'10.5281/zenodo.3750267',
 'elbow':'10.1242/jeb.069567','epiphysis':'10.1371/journal.pone.0013120','carpenter':'10.1007/BF03043773',
 'boyd':'10.1109/TRO.2007.910774','conic':'10.1007/s12532-026-00320-7','negative':'10.1186/s12983-019-0342-9',
 'drop':'10.1002/zoo.1430050209','deer':'10.1371/journal.pbio.3000493','swine':'10.1186/s12711-024-00941-3',
 'norm':'10.1111/brv.12879','lande_plastic':'10.1111/j.1420-9101.2009.01754.x','skink':'10.1007/s10071-016-1068-0',
 'gecko':'10.1002/ece3.71560','invasion':'10.1073/pnas.0408145102',
 'gape':'10.1098/rsos.150495','cervical':'10.1002/ar.20563',
 'coast':'10.5281/zenodo.7994000','coastpaper':'10.1016/j.earscirev.2020.103463',
 'bering':'10.1111/jbi.12310','exchange':'10.1093/nsr/nwz035',
 'life_method':'10.1111/pala.12576','life_code':'10.5281/zenodo.4923285','life_sup':'10.5281/zenodo.4923287',
 'growth_modes':'10.1126/science.adc8714','life_tables':'10.1126/science.1125721','growth_rate':'10.1038/nature02699',
 'philox':'10.1145/2063384.2063405','body_scav':'10.1086/686094','ruxton':'10.1098/rspb.2002.2279',
 'carbone':'10.1098/rspb.2010.2497','activity':'10.1038/s41559-017-0386-1',
 'food_dme':'10.1002/ar.25024','scent':'10.1098/rspb.2008.1075','sense':'10.1002/ar.20983',
 'puncture':'10.1016/j.cub.2018.03.042','scales':'10.1098/rsbl.2017.0092',
 'experience':'10.1098/rspb.2009.0602','strategy':'10.1098/rsif.2007.1348',
 'scherer':'10.1098/rspb.2026.0528','scherer_data':'10.6084/m9.figshare.30374509.v1',
 'padian':'10.4202/app.00921.2021','caspar':'10.1002/ar.25459','dragons':'10.1371/journal.pone.0223872',
 'phanda':'10.1126/science.adk3705','maps':'10.5281/zenodo.5460860',
 'foam':'10.1016/j.dib.2022.108424','foamdata':'10.5281/zenodo.6620748',
 'miller':'10.1126/sciadv.aaz1346','sea':'10.1594/PANGAEA.923126','smoothed':'10.1594/PANGAEA.923139',
 'andermann':'10.1038/s41467-022-32300-5','anddata':'10.5281/zenodo.6492100',
 'kukla':'10.1029/2021AV000566','skeels':'10.1371/journal.pbio.3004077','skeelsdata':'10.5281/zenodo.23181011',
 'miami':'10.1007/978-3-642-80913-2','learning':'10.1086/605370',
 'rare':'10.1016/S0927-0507(06)13011-X',
 'valley':'10.1016/j.tpb.2009.02.006','metastable':'10.1214/19-AAP1487','finite':'10.1534/genetics.112.144980',
 'grouped':'10.48550/arXiv.1502.06644','colors':'10.48550/arXiv.1702.04296','hmm':'10.3150/14-BEJ631',
 'huber':'10.1214/aos/1176342363','minimax':'10.1109/18.272453',
 'jagers':'10.1073/pnas.0610816104','barbour':'10.1239/aap/1449859806','brightwell':'10.1007/s00285-018-1210-5',
 'geritzbook':'10.1017/CBO9781139342179.005','specialize':'10.1086/510635',
 'geritz':'10.1023/A:1006554906681','troost':'10.1007/s10682-007-9209-1','evolve':'10.1016/j.jtbi.2010.09.038',
 'stickleback':'10.1554/03-326','branching':'10.1086/303417','extension':'10.1007/s00285-013-0725-z',
 'derivative':'10.1214/aos/1176324707','recovery':'10.1093/imanum/3.3.327','strip2':'10.1070/IM1995v045n01ABEH001635','trees':'10.2307/3318681',
 'bernstein':'10.1515/9783110269338','copula':'10.1007/978-94-011-5532-8_16','asymmetry':'10.1016/j.fss.2025.109496',
 'bridge':'10.1093/biomet/90.4.765','simon':'10.1155/S1073792804141664','hawks':'10.1093/beheco/araa145','strip':'10.48550/arXiv.1801.04363',
 'wu':'10.1109/tit.2016.2548468','capture_id':'10.1111/j.1541-0420.2006.00637_1.x','logit_panel':'10.48550/arXiv.2105.00879',
 'dragon':'10.7717/peerj.7881','cheetah':'10.1016/j.anbehav.2012.06.027','space':'10.1098/rspb.2014.2121',
 'correction':'10.1371/journal.pone.0097055','bisons':'10.1371/journal.pone.0112884',
 'avianG':'10.1371/journal.pone.0090444',
 'logconcave':'10.1007/s00199-004-0514-4','pursuit':'10.1111/brv.13105',
 'handling':'10.1890/0012-9615(2002)072[0095:PFRDBH]2.0.CO;2',
 'price':'10.1038/227520a0','clopper':'10.1093/biomet/26.4.404',
 'wolf':'10.1111/j.1365-2656.2008.01517.x','portalier':'10.1111/1365-2435.13254','id':'10.1111/nrm.12382',
 'size_response':'10.1111/j.0021-8790.2004.00800.x','floyd':'10.1145/367766.368168','warshall':'10.1145/321105.321107',
 'neutral':'10.1111/j.1558-5646.1986.tb00561.x','lande':'10.1111/j.1558-5646.1979.tb04694.x',
 'lande76':'10.1111/j.1558-5646.1976.tb00911.x','frequency':'10.1111/eva.12714',
 'sex':'10.1086/658344','stress':'10.1098/rstb.2012.0079','rescue':'10.2307/2410305',
 'preference':'10.1371/journal.pone.0101054','speed_mass':'10.1002/ece3.6411',
 'sellers':'10.7717/peerj.3420','scan':'10.6084/m9.figshare.4700275.v1',
 'turning':'10.7717/peerj.6432','bite':'10.1038/s41598-017-02161-w',
 'rowe':'10.1016/j.isci.2024.110679','rowe_catalog':'10.17632/7sshbwc6ms.1',
 'shape':'10.1111/brv.70026','kubo':'10.1098/rsos.241178','kubo_files':'10.6084/m9.figshare.28054260.v1',
 'croc':'10.1371/journal.pone.0031781','transport':'10.1371/journal.pone.0007783',
 'census':'10.1371/journal.pone.0016574','codron':'10.1371/journal.pone.0077110',
 'temperature':'10.1126/sciadv.aeb7653','sakamoto':'10.7717/peerj.13731',
 'stride':'10.1371/journal.pone.0223698','isotope':'10.1594/PANGAEA.917660',
 'earth':'10.1126/science.aba6853','growth':'10.7717/peerj.20469',
 'gorgo':'10.1126/sciadv.adi0505','young':'10.1002/ece3.10693','wild':'10.34894/RIVFHW',
 'edmonto':'10.1111/joa.13679','quad':'10.1186/1741-7007-10-60',
 'maiasaura':'10.1017/pab.2015.19','taphonomy':'10.1017/pab.2021.35',
 'reassessment':'10.1038/s41586-025-09801-6','nutrients':'10.1038/s41559-026-03248-2',
 'energy':'10.1093/evolut/qpag117','abundance':'10.1126/science.abc8300','vitals':'10.1111/pala.12648',
 'healed':'10.1073/pnas.1216534110','genetic':'10.1098/rstb.2009.0317',
 'lynch':'10.1111/j.1558-5646.1995.tb05967.x','theory':'10.1111/eva.12127',
 'prior':'10.1111/jeb.13147','mathur':'10.64898/2026.09.29.755513','transfer':'10.1111/ele.70033',
 'theropods':'10.5281/zenodo.24405008','fat':'10.1371/journal.pone.0290459',
 'web':'10.1126/sciadv.add5040','communities':'10.1073/pnas.1202196109',
 'maximum':'10.1002/ece3.11658','uncertainty':'10.1371/journal.pone.0026037',
 'body_size':'10.1098/rspb.2018.1932','evo_robot':'10.1098/rspb.2007.0846'
}
def flatten(x):
    return re.sub(r'\s+',' ',re.sub(r'<.*?>','',html.unescape(html.unescape(x or '')))).strip()
def normalize(service,x):
    if service=='crossref':
        x=x['message']
        title=x['title'][0];year=x['published']['date-parts'][0][0]
        authors=[a.get('family',a.get('name',''))+(' '+a.get('given','') if a.get('given') else '') for a in x.get('author',[])]
        where=x['container-title'][0] if x.get('container-title') else x.get('publisher','')
        v=x.get('volume','');p=x.get('page',x.get('article-number',''))
        kind=x.get('type','')
    else:
        q=x['data']['attributes']
        title=q['titles'][0]['title'];year=q['publicationYear']
        authors=[v['name'] for v in q['creators']]
        where=q['publisher'];v=q.get('version','') or '';p='';kind=q['types']['resourceTypeGeneral']
    return dict(year=year,authors=[flatten(n) for n in authors],title=flatten(title),source=flatten(where),volume=v,pages=p,kind=kind,service=service)
def getref(key):
    doi=KEYS[key]
    fn=S/'metadata'/(key+'.json')
    if fn.exists() and get(fn)['doi']==doi:return get(fn)
    endpoint='crossref' if not doi.startswith(('10.48550/','10.1594/','10.34894/','10.5281/','10.6084/','10.17632/')) else 'datacite'
    base={'crossref':'https://api.crossref.org/works/','datacite':'https://api.datacite.org/dois/'}[endpoint]
    for attempt in range(3):
        try:
            r=requests.get(base+doi,timeout=18)
            if r.status_code==404:break
            r.raise_for_status()
            result=dict(key=key,doi=doi,**normalize(endpoint,r.json()))
            put(fn,result);time.sleep(.28)
            return result
        except Exception as e:
            if attempt==2:print(key,str(e)[:90],flush=True)
            else:time.sleep(1+attempt*2)
    print('Missing',key,flush=True);return None
def save():
    entries=[get(S/'metadata'/(key+'.json')) for key in KEYS]
    assert all(a['doi']==KEYS[a['key']] for a in entries)
    put(S/'references.json',entries)
    rows=[]
    for a in entries:
        b=a.copy();b['authors']=' | '.join(a['authors']);rows.append(b)
    dump(S/'references.csv',rows)
    print('Citations',len(rows))
if __name__=='__main__':
    if '--refresh' in sys.argv:
        with ThreadPoolExecutor(2) as pool:list(pool.map(getref,KEYS))
    save()