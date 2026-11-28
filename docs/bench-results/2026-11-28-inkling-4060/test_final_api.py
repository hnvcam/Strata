import json,time,urllib.request
from pathlib import Path
out=Path('/home/hnvcam/Workplace/Strata/docs/bench-results/2026-11-28-inkling-4060')
def call(name,body):
 req=urllib.request.Request('http://127.0.0.1:1234/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=300) as r:d=json.load(r)
 (out/(name+'.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');print(name,json.dumps(d['choices'][0],ensure_ascii=False),flush=True);return d
d=call('final-default-api',{'model':'inkling-2-mini-sq-10','messages':[{'role':'user','content':'What is 17 plus 25? Give only the number.'}],'max_tokens':128})
assert '42' in (d['choices'][0]['message'].get('content') or '')
d=call('final-tool-api',{'model':'inkling-2-mini-sq-10','messages':[{'role':'user','content':'Call lookup_weather for Hanoi.'}],'temperature':0,'reasoning_effort':'none','max_tokens':128,'tools':[{'type':'function','function':{'name':'lookup_weather','description':'Look up the weather for a city.','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}],'tool_choice':{'type':'function','function':{'name':'lookup_weather'}}})
assert d['choices'][0]['message'].get('tool_calls'),d
assert d['choices'][0]['message']['tool_calls'][0]['function']['name']=='lookup_weather'
