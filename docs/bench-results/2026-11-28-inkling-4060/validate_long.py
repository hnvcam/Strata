import json,time,urllib.request
from pathlib import Path
out=Path('/home/hnvcam/Workplace/Strata/docs/bench-results/2026-11-28-inkling-4060')
text='Read the following synthetic records carefully.\n'+''.join(f'Record {i:04d}: city C{i:04d}, value {10000+i}, checksum K{i:04d}.\n' for i in range(256))+'\nReturn only the checksum for record 0173.'
messages=[{'role':'user','content':text}];rows=[]
for expected in ('K0173','K0255'):
 body={'model':'inkling-2-mini-sq-10','messages':messages,'temperature':0,'reasoning_effort':'none','max_tokens':48}
 req=urllib.request.Request('http://127.0.0.1:1234/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 t=time.monotonic()
 with urllib.request.urlopen(req,timeout=900) as r:d=json.load(r)
 answer=d['choices'][0]['message']['content'];rows.append({'expected':expected,'correct':expected in answer,'wall_s':time.monotonic()-t,'response':d})
 (out/'long-context-validation.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(rows[-1]),flush=True)
 if expected not in answer:raise RuntimeError('Unexpected retrieval answer')
 messages.extend([{'role':'assistant','content':answer},{'role':'user','content':'Now return only the checksum for record 0255.'}])
