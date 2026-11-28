import json,time,urllib.request,sys,hashlib,os
from pathlib import Path
out=Path(sys.argv[1]);label=sys.argv[2];out.mkdir(parents=True,exist_ok=True)
prompts=[('english','Write a detailed practical guide to finding and fixing a slow Python data-processing program. Include profiling, memory allocation, file I/O, parallelism, and a complete example. Continue until you have covered each topic thoroughly.'),('vietnamese','Hãy viết một hướng dẫn chi tiết bằng tiếng Việt về cách xây dựng một ứng dụng ghi chú cá nhân có tìm kiếm, đồng bộ và sao lưu. Giải thích kiến trúc, định dạng dữ liệu, xử lý lỗi và đưa ví dụ cụ thể.'),('code','Write a complete Python module implementing a bounded, thread-safe LRU cache with TTL expiration, type hints, docstrings and tests. Explain the lock strategy and the expiration behavior. Include all code without abbreviation.')]
rows=[]
for round in range(int(os.environ.get('BENCH_ROUNDS','2'))):
 for kind,prompt in prompts:
  body={'model':'inkling-2-mini-sq-10','messages':[{'role':'user','content':prompt}],'temperature':float(os.environ.get('BENCH_TEMP','0')),'reasoning_effort':'none','max_tokens':192,'stream':True,'stream_options':{'include_usage':True}}
  if float(os.environ.get('BENCH_TEMP','0')) != 0: body['seed']=12345
  req=urllib.request.Request('http://127.0.0.1:1234/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
  started_at=time.time();t0=time.monotonic();first=None;chunks=[];usage=timings=None;finish=None
  with urllib.request.urlopen(req,timeout=600) as r:
   for line in r:
    if not line.startswith(b'data: '):continue
    payload=line[6:].strip()
    if payload==b'[DONE]':break
    d=json.loads(payload)
    if d.get('error'):raise RuntimeError(d['error'])
    if d.get('usage'):usage=d['usage']
    if d.get('timings'):timings=d['timings']
    for c in d.get('choices',[]):
     delta=c.get('delta',{});text=delta.get('content') or delta.get('reasoning_content') or ''
     if text:
      if first is None:first=time.monotonic()
      chunks.append(text)
     if c.get('finish_reason'):finish=c['finish_reason']
  end=time.monotonic();text=''.join(chunks)
  row={'started_at_unix':started_at,'variant':label,'round':round,'kind':kind,'wall_s':end-t0,'ttft_s':None if first is None else first-t0,'usage':usage,'timings':timings,'finish':finish,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'text':text,'request':body};rows.append(row)
  (out/(label+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
  print(json.dumps({k:row[k] for k in ('variant','round','kind','wall_s','ttft_s','usage','timings')},ensure_ascii=False),flush=True)
