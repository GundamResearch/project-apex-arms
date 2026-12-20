"""Re-run qualitative scoping screen. Counts are database snapshots, not proof of novelty."""
from pathlib import Path
import datetime, csv,re,json,time,sys,requests,hashlib
OUT=Path(sys.argv[1] if len(sys.argv)>1 else 'data/screen'); OUT.mkdir(exist_ok=True,parents=True)
today=datetime.datetime.now(datetime.timezone.utc).isoformat()
dino='(dinosaur* OR tyrannosaur* OR theropod*)'
rex='(tyrannosaur* OR "T. rex")'
model='(simulat* OR "agent-based" OR "individual-based" OR "evolutionary model" OR "quantitative genetics" OR "artificial life" OR "eco-evolutionary")'
whatif='(counterfactual* OR \"speculative evolution\" OR \"alternative evolution\" OR \"alternate evolution\" OR \"alternative history\" OR \"hypothetical evolution\")'
boundary='(Chicxulub OR asteroid* OR "end Cretaceous" OR "K-Pg" OR "Cretaceous Paleogene")'
mech='(biomechan* OR locomot* OR musculoskelet* OR "bite force" OR biomechanic*)'
qs={'rex_mechanics':rex+' AND '+mech,'counterfactual':dino+' AND '+whatif,'impact_models':dino+' AND '+boundary+' AND '+model,'rex_models':rex+' AND '+model, 'mechanics_evo':dino+' AND '+mech+' AND (coevol* OR "co-evolution" OR "eco-evolutionary" OR "evolutionary simulation" OR "evolutionary robotics" OR "individual-based" OR "agent-based" OR "artificial life")','intersection':rex+' AND '+boundary+' AND '+model+' AND (evol* OR adapt*)'}
records={}; counts=[];session=requests.Session()
for key,q in qs.items():
 query='TITLE_ABS:('+q+')'
 url='https://www.ebi.ac.uk/europepmc/webservices/rest/search'
 params=dict(query=query,format='json',pageSize=500)
 for i in range(4):
  try:
   r=session.get(url,params=params,timeout=32);r.raise_for_status();v=r.json();break
  except Exception:
   if i==3:raise
   time.sleep(3)
 total=int(v['hitCount'])
 count=v['resultList']['result']; assert len(count)==total
 print(key,total,len(count),flush=True)
 counts.append(dict(snapshot_utc=today,source='Europe PMC',set=key,query=query,url=r.url,count=total,retrieved=len(count),digest=hashlib.sha256(r.content).hexdigest()))
 for x in count:
  rid=x.get('doi') or x['source']+':'+x['id']
  y=records.setdefault(rid,dict(doi_or_id=rid,year=x.get('pubYear',''),title=x.get('title',''),authors=x.get('authorString',''),sets=''))
  y['sets']+=key+' '
 time.sleep(.35)
def dump(k,rows):
 with (OUT/k).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
dump('queries.csv',counts)
dump('records.csv',list(records.values()))
print('total',len(records))
