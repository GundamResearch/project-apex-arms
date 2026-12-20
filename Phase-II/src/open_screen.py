"""Independent secondary screen. Public unauthenticated search, metadata only."""
import csv,sys,time,requests,json,datetime
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('data/screen')
root.mkdir(exist_ok=True,parents=True)
d='(tyrannosaur* OR theropod* OR dinosaur*)'
r='(tyrannosaur* OR "T. rex")'
A='(Chicxulub OR asteroid* OR "end-Cretaceous" OR "K-Pg" OR "Cretaceous-Paleogene")'
B='(simulat* OR "eco-evolutionary" OR "agent-based" OR "individual-based" OR "artificial life" OR "evolutionary model" OR "adaptive dynamics" OR "phenotypic evolution")'
sets={'counterfactual':d+' AND ("speculative evolution" OR counterfactual* OR "alternative evolution" OR "if the dinosaurs" OR "without the asteroid" OR "if the asteroid" OR "if dinosaurs" OR "missed Earth")','rex_impact':r+' AND '+A+' AND '+B,'evolution_models':d+' AND ("evolutionary simulation" OR "eco-evolutionary" OR "evolutionary robotics" OR "agent-based model" OR "individual-based model" OR "artificial life" OR "adaptive dynamics")','impact':d+' AND '+A+' AND '+B}
date=datetime.datetime.now(datetime.timezone.utc).isoformat()
session=requests.Session(); rec={};counts=[]
for k,q in sets.items():
 params={'filter':'title_and_abstract.search.exact:'+q,'per_page':150,'select':'id,display_name,doi,publication_year'}
 for i in range(3):
  try:
   r=session.get('https://api.openalex.org/works',params=params,timeout=20);r.raise_for_status();break
  except Exception as e:
   print(r.text[:140])
   if i==2:raise
   time.sleep(4)
 a=r.json()
 total=a['meta']['count']
 print(k,total,len(a['results']),flush=True)
 counts.append(dict(snapshot_utc=date,source='OpenAlex',set=k,query=q,url=r.url,count=total,retrieved=len(a['results'])))
 for item in a['results']:
  id=(item['doi'] or item['id']).replace('https://doi.org/','')
  y=rec.setdefault(id,dict(doi_or_id=id,year=item['publication_year'],title=item['display_name'],sets=''))
  y['sets']+=k+' '
 time.sleep(1)
for k,rows in [('open_queries',counts),('open_records',list(rec.values()))]:
 with (root/(k+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('total',len(rec))