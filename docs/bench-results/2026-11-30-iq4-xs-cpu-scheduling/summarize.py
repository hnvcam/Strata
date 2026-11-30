"""Summarize saved requests; does not send requests or change runtime settings."""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent

def summary(d):
    rows = d['runs']
    ts = [r['response']['timings'] for r in rows]
    if not ts:
        return {'label': d['label'], 'status': d.get('status', 'running'), 'requests': 0}
    cpu_ms = windows = jobs = 0
    file_wait_ms = 0
    by_language = {}
    for r, t in zip(rows, ts):
        kind = r['label'].rsplit('-', 1)[0]
        b = by_language.setdefault(kind, {'tokens': 0, 'ms': 0})
        b['tokens'] += t['predicted_n']; b['ms'] += t['predicted_ms']
        for line in r['engine_log'].splitlines():
            m = re.search(r'strata decode timing: (\d+) windows.*?CPU ([\d.]+)\].*?CPU experts ([\d.]+) \(([\d.]+) entries\)', line)
            if m:
                w, c, j, _ = map(float, m.groups())
                windows += w; cpu_ms += w * c; jobs += w * j * 48
            m = re.search(r'decode waited ([\d.]+) ms in (\d+) fetches', line)
            if m: file_wait_ms += float(m[1])
    n = sum(t['predicted_n'] for t in ts)
    ms = sum(t['predicted_ms'] for t in ts)
    startup = d.get('startup_log', '')
    return {'label': d['label'], 'variant': d['variant'], 'status': d.get('status', 'running'), 'requests': len(rows),
        'tokens': n, 'decode_ms': ms, 'weighted_tps': n * 1000 / ms,
        'language_tps': {k: v['tokens'] * 1000 / v['ms'] for k, v in by_language.items()},
        'draft_acceptance': sum(t.get('draft_n_accepted', 0) for t in ts) / max(1, sum(t.get('draft_n', 0) for t in ts)),
        'cpu_expert_ms_per_output_token': cpu_ms / n,
        'cpu_expert_us_per_distinct_job_approx': cpu_ms * 1000 / jobs if jobs else None,
        'cpu_expert_ms_per_window': cpu_ms / windows if windows else None,
        'logged_file_wait_ms_per_output_token': file_wait_ms / n,
        'static_slices': 'static row slices on' in startup,
        'ram_budget_line': next((s for s in startup.splitlines() if 'RAM budget ' in s), None),
        'cache_lines': [s for s in startup.splitlines() if 'expert cache ' in s and ('slots' in s or 'GiB of VRAM' in s)],
        'worker_line': next((s for s in startup.splitlines() if 'pool workers on logical processors' in s), None),
        'production_unchanged': d.get('production_unchanged'),
        'long_prompt_timings': d.get('long_prompt', {}).get('response', {}).get('timings'),
        'choice_hashes': {r['label']: r['choices_sha256'] for r in rows}}

if __name__ == '__main__':
    result = [summary(json.loads(p.read_text())) for p in sorted(OUT.glob('*-results.json'))]
    (OUT / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for d in result:
        print(d['label'], d['status'], d['requests'], round(d.get('weighted_tps', 0), 2),
            'CPU ms/token', round(d.get('cpu_expert_ms_per_output_token', 0), 2),
            'CPU us/job', round(d.get('cpu_expert_us_per_distinct_job_approx') or 0, 2),
            'file wait ms/token', round(d.get('logged_file_wait_ms_per_output_token', 0), 2))
