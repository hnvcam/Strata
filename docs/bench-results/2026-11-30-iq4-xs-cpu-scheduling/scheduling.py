"""Approved scheduling-only comparison. Never edits production config/profile/runtime."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE_PATH = ROOT / 'strata-iq4_xs.json'
BASE = json.loads(BASE_PATH.read_text())
# Production now carries the selected settings. Reconstruct the measured default
# before applying a variant, so rerunning "baseline" still means the default pool.
for key in ('STRATA_L3_PF', 'STRATA_POOL_STATIC', 'STRATA_POOL_DEP'):
    BASE.get('env', {}).pop(key, None)
for flag in ('--pool-workers', '--pool-affinity', '--pool-tasks'):
    while flag in BASE['args']:
        at = BASE['args'].index(flag)
        del BASE['args'][at:at + 2]
PORT = 1236
VARIANTS = {
    'baseline': ({}, []),
    'dynamic': ({'STRATA_L3_PF': '0', 'STRATA_POOL_STATIC': '0'}, []),
    'dynamic-two-phase': ({'STRATA_L3_PF': '0', 'STRATA_POOL_STATIC': '0', 'STRATA_POOL_DEP': '0'}, []),
    'p-cores-two-phase': ({'STRATA_L3_PF': '0', 'STRATA_POOL_STATIC': '0', 'STRATA_POOL_DEP': '0'}, ['--pool-affinity', 'p-cores']),
    'all-cores-two-phase': ({'STRATA_L3_PF': '0', 'STRATA_POOL_STATIC': '0', 'STRATA_POOL_DEP': '0'}, ['--pool-workers', '13']),
    'dynamic-two-phase-tasks60': ({'STRATA_L3_PF': '0', 'STRATA_POOL_STATIC': '0', 'STRATA_POOL_DEP': '0'}, ['--pool-tasks', '60']),
}
PROMPTS = [
    ('english', 'Write a detailed practical guide to finding and fixing a slow Python data-processing program. Include profiling, memory allocation, file I/O, parallelism, and a complete example. Continue until you have covered each topic thoroughly.'),
    ('code', 'Write a complete Python module implementing a bounded, thread-safe LRU cache with TTL expiration, type hints, docstrings and tests. Explain the lock strategy and expiration behavior. Include all code without abbreviation.'),
    ('vietnamese', 'Hãy viết một hướng dẫn chi tiết bằng tiếng Việt về cách xây dựng một ứng dụng ghi chú cá nhân có tìm kiếm, đồng bộ và sao lưu. Giải thích kiến trúc, định dạng dữ liệu, xử lý lỗi và đưa ví dụ cụ thể.'),
]

def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def gpu():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current', '--format=csv,noheader'], text=True)

def http(route, body=None, timeout=900):
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}' + route,
        data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()) from e

def request(text, n):
    return {'model': BASE['model_name'], 'messages': [{'role': 'user', 'content': text}],
        'temperature': 0, 'top_p': 1, 'top_k': 0, 'seed': 1234, 'max_tokens': n,
        'reasoning_effort': 'none', 'chat_template_kwargs': {'enable_thinking': False}, 'stream': False}

def one(label, text, n, log):
    at = log.stat().st_size
    req = request(text, n)
    start = time.monotonic()
    res = http('/v1/chat/completions', req)
    if res.get('error') or not res.get('timings'):
        raise RuntimeError(res)
    row = {'label': label, 'request': req, 'response': res, 'wall_s': time.monotonic() - start,
        'engine_log': log.read_text()[at:], 'choices_sha256': hashlib.sha256(json.dumps(res.get('choices'), sort_keys=True, ensure_ascii=False).encode()).hexdigest()}
    print(json.dumps({'label': label, 'timings': res['timings']}, ensure_ascii=False), flush=True)
    return row

def run(variant, label, rounds, tokens, long_prompt):
    changes, args = VARIANTS[variant]
    result_path = OUT / f'{label}-results.json'
    if result_path.exists():
        raise RuntimeError('Refusing to overwrite an existing run: ' + label)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(('127.0.0.1', PORT))
    mem = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    if any(int(x) > 512 for x in mem.splitlines()):
        raise RuntimeError('A GPU is occupied: ' + mem)
    seed = OUT / 'profile-seed.bin'
    prod_profile = Path(BASE['args'][BASE['args'].index('--expert-profile') + 1])
    if not seed.exists():
        shutil.copyfile(prod_profile, seed)
    profile = OUT / f'{label}-profile.bin'
    shutil.copyfile(seed, profile)
    protected = [BASE_PATH, Path(BASE['exe']), prod_profile,
        Path(BASE['args'][BASE['args'].index('--mtp') + 1]) / 'draft_vocab.bin']
    before = {str(p): digest(p) for p in protected}
    cfg = copy.deepcopy(BASE)
    cfg.update(host='127.0.0.1', port=PORT, log=str(OUT / f'{label}-engine.log'))
    for flag in ['--expert-profile', '--expert-profile-save']:
        if flag in cfg['args']:
            cfg['args'][cfg['args'].index(flag) + 1] = str(profile)
    # Keep MTP, adaptation, placement, context and memory settings. Disable suffix lookup identically.
    cfg['args'] += ['--suffix-draft', '0'] + args
    for key in list(cfg):
        if key.startswith('chunk_cache_disk'):
            del cfg[key]
    cfg['env'] = {**cfg.get('env', {}), 'STRATA_ROUTE_TAIL_SKIP': '0', 'STRATA_DECODE_TIMING': '1', **changes}
    config_path = OUT / f'{label}-config.json'
    save(config_path, cfg)
    result = {'label': label, 'variant': variant, 'config': cfg, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'protected_before': before, 'profile_seed_sha256': digest(seed), 'runs': [], 'gpu_before': gpu(),
        'method': 'Existing installed engine; original GPU order/split, context, Q2 MTP/full vocabulary, PCIe fraction, RAM budget and adaptive expert cache. Greedy, tail skip off, suffix lookup off for every arm. Independent profile copy per start; no production writes. Warmup excluded.'}
    save(result_path, result)
    log = Path(cfg['log'])
    done = threading.Event()
    def observe():
        with (OUT / f'{label}-telemetry.jsonl').open('w') as f:
            while not done.is_set():
                try:
                    record = {'time': time.time(), 'gpu': gpu(), 'meminfo': '\n'.join(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('MemAvailable:', 'SwapFree:', 'Mlocked:')))}
                    f.write(json.dumps(record) + '\n'); f.flush()
                except Exception as e:
                    f.write(json.dumps({'error': str(e)}) + '\n')
                done.wait(3)
    monitor = threading.Thread(target=observe, daemon=True)
    console = (OUT / f'{label}-server.log').open('w')
    proc = None
    try:
        env = os.environ.copy()
        for key in ['STRATA_L3_PF', 'STRATA_POOL_STATIC', 'STRATA_POOL_DEP', 'STRATA_POOL_CORES', 'STRATA_FORCE_AVX2', 'STRATA_VERIFY_PROFILE', 'STRATA_DIAG_POOL']:
            env.pop(key, None)
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        proc = subprocess.Popen([str(ROOT / '.venv/bin/python'), '-B', str(ROOT / 'terminal/serve/server.py'),
            '--engine', 'strata', '--config', str(config_path), '--host', '127.0.0.1', '--port', str(PORT), '--offline'],
            cwd=ROOT, env=env, stdout=console, stderr=subprocess.STDOUT, start_new_session=True)
        result['server_pid'] = proc.pid
        save(result_path, result)
        monitor.start()
        start = time.monotonic()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f'Server exited {proc.returncode}; see {console.name}')
            try:
                health = http('/health', timeout=2)
                if health.get('loaded'):
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            if time.monotonic() - start > 420:
                raise TimeoutError('Startup timeout')
            time.sleep(1)
        result['load_s'] = time.monotonic() - start
        result['startup_log'] = log.read_text()
        if '248320' not in result['startup_log'] or 'engine 0.1.70' not in result['startup_log']:
            raise RuntimeError('Expected engine/full draft vocabulary not confirmed')
        print(label + ': READY', flush=True)
        for line in result['startup_log'].splitlines():
            if any(s in line for s in ['GPU 0:', 'runs layers', 'expert cache ', 'static row', 'L3 prefetch', 'pool workers', 'draft head over']):
                print(line, flush=True)
        result['warmup'] = one('warmup', 'Explain the difference between RAM and SSD storage in a personal computer.', 128, log)
        save(result_path, result)
        for r in range(rounds):
            for kind, text in PROMPTS:
                result['runs'].append(one(f'{kind}-{r+1}', text, tokens, log))
                save(result_path, result)
        if long_prompt:
            notes = '\n'.join(f'Entry {i:04d}: The maintenance team inspected the water pump, checked the pressure gauge, replaced a worn seal, and recorded the result in the service log.' for i in range(1, 281))
            text = 'Read these maintenance notes and then write a detailed general checklist covering inspection, diagnosis, repair and documentation.\n' + notes + '\nWrite the checklist without listing individual entry numbers.'
            result['long_prompt'] = one('long-prompt', text, 256, log)
            save(result_path, result)
        result['gpu_loaded'] = gpu()
        result['status'] = 'complete'
    except BaseException as e:
        result['status'] = 'failed'
        result['error'] = repr(e)
        raise
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        console.close()
        done.set()
        if monitor.is_alive(): monitor.join(timeout=10)
        time.sleep(2)
        result['protected_after'] = {str(p): digest(p) for p in protected}
        result['production_unchanged'] = result['protected_after'] == before
        result['gpu_after'] = gpu()
        result['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        save(result_path, result)
        print(label + ': ' + result['status'] + '; production unchanged=' + str(result['production_unchanged']), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=VARIANTS)
    ap.add_argument('--label')
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--tokens', type=int, default=384)
    ap.add_argument('--long', action='store_true')
    a = ap.parse_args()
    run(a.variant, a.label or a.variant, a.rounds, a.tokens, a.long)
