"""Run from the repository root. Capture the unmodified engine once with --record."""
import argparse, json, math, resource, signal, statistics, subprocess, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--model', default='models/qwen35-4b-q4g64-mtp.qgb')
p.add_argument('--binary', default='build/qgb_engine')
p.add_argument('--shader', default='engine/shaders/qwen35.metal')
p.add_argument('--gold', type=Path, default=Path('bench/gold.json'))
p.add_argument('--record', action='store_true')
p.add_argument('--trials', type=int, default=5)
p.add_argument('--draft', type=int, default=4)
p.add_argument('--shortlist', type=int, default=49152)
a = p.parse_args()
if a.trials < 5:
    p.error('at least five timed trials required')
prompts = json.loads(Path('bench/prompts.json').read_text())
gold = None if a.record else json.loads(a.gold.read_text())
cmd = [a.binary, '--model', a.model, '--shader', a.shader, '--max-seq', '1024']
def timeout(*_):
    raise TimeoutError('engine request')
signal.signal(signal.SIGALRM, timeout)
def run():
    tokens, gen, pp, accepted, drafts = [], 0, 0, 0, 0
    start = time.perf_counter()
    for ids in prompts:
        signal.alarm(45)
        print('RUN', 96, 0, a.draft, a.shortlist, len(ids), *ids, file=proc.stdin, flush=True)
        for line in proc.stdout:
            if line.startswith('OK '):
                break
        else:
            raise RuntimeError('engine exited')
        signal.alarm(0)
        fields = line.split()
        output = list(map(int, fields[10:]))
        if len(output) != 96 or int(fields[4]) != len(output) or int(fields[1]):
            raise ValueError(line)
        pp += float(fields[3])
        gen += float(fields[5])
        accepted += int(fields[6])
        drafts += int(fields[7])
        tokens.append(output)
    wall = 1000 * (time.perf_counter() - start)
    if gold is not None and tokens != gold:
        raise ValueError('greedy token mismatch ' + str([(i,j,x,y) for i,(r,s) in enumerate(zip(tokens,gold)) for j,(x,y) in enumerate(zip(r,s)) if x!=y][:3]))
    return tokens, dict(tps=95000*len(tokens)/gen, wall_ms=wall, pp_ms=pp, gen_ms=gen,
                        overhead_ms=wall-pp-gen, accepted=accepted, drafts=drafts)
def stats(xs):
    return dict(median=statistics.median(xs), p95=sorted(xs)[math.ceil(.95*len(xs))-1],
                variance=statistics.variance(xs), samples=xs)
with subprocess.Popen(cmd+['--mode','serve-stdio'], stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE, text=True) as proc:
    try:
        first, _ = run()
        if gold is None:
            gold = first
        run()
        rows = [run()[1] for _ in range(a.trials)]
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
if proc.returncode:
    raise RuntimeError(proc.returncode)
if a.record:
    with a.gold.open('x') as f:
        json.dump(gold, f)
print(json.dumps(dict(gate=True, faults_including_load=usage.ru_majflt,
                      cpu_s=usage.ru_utime+usage.ru_stime,
                      **{k:stats([r[k] for r in rows]) for k in rows[0]})))
