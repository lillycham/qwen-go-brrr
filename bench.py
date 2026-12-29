"""Run from the repository root. Capture the unmodified engine once with --record."""
import contextlib, argparse, json, math, resource, signal, statistics, subprocess, sys, time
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
p.add_argument('--control-binary')
p.add_argument('--control-model')
p.add_argument('--control-shader')
p.add_argument('--context', action='store_true', help='Use the long repository retrieval prompt')
p.add_argument("--needle", action="store_true", help="Look up a record present in the repository prompt")
a = p.parse_args()
if a.trials < 5:
    p.error('at least five timed trials required')
prompts = json.loads(Path('bench/context.json' if a.context else 'bench/prompts.json').read_text())
if a.needle:
    a.context = True
    prompts = json.loads(Path("bench/needle.json").read_text())
gold = None if a.record else json.loads(a.gold.read_text())
def timeout(*_):
    raise TimeoutError('engine request')
signal.signal(signal.SIGALRM, timeout)


def request(proc, ids):
    start = time.perf_counter()
    signal.alarm(120 if a.context else 45)
    print('RUN', 96, 0, a.draft, a.shortlist, len(ids), *ids, file=proc.stdin, flush=True)
    for line in proc.stdout:
        if line.startswith('OK '):
            break
    else:
        raise RuntimeError('engine exited')
    signal.alarm(0)
    fields = line.split()
    output = list(map(int, fields[10:]))
    if (len(output) != 96 and not (a.context and 1 < len(output) < 96)) or int(fields[4]) != len(output) or int(fields[1]):
        raise ValueError(line)
    wall = 1000 * (time.perf_counter() - start)
    return output, float(fields[3]), float(fields[5]), int(fields[6]), int(fields[7]), wall


def aggregate(batch):
    tokens, pp, gen, accepted, drafts, wall = map(list, zip(*batch))
    pp, gen, accepted, drafts, wall = map(sum, (pp, gen, accepted, drafts, wall))
    if gold is not None and tokens != gold:
        raise ValueError('greedy token mismatch ' + str([(i,j,x,y) for i,(r,s) in enumerate(zip(tokens,gold)) for j,(x,y) in enumerate(zip(r,s)) if x!=y][:3]))
    return tokens, dict(tps=1000 * sum(len(t)-1 for t in tokens) / gen, pp_tps=1000 * sum(map(len, prompts)) / pp, wall_ms=wall, pp_ms=pp, gen_ms=gen,
                        overhead_ms=wall-pp-gen, accepted=accepted, drafts=drafts)


def stats(xs):
    return dict(median=statistics.median(xs), p95=sorted(xs)[math.ceil(.95*len(xs))-1],
                variance=statistics.variance(xs), samples=xs)


@contextlib.contextmanager
def engine(binary, shader, model):
    command = [binary, '--model', model, '--shader', shader, '--max-seq', '5120' if a.context else '1024', '--mode', 'serve-stdio']
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.returncode:
            raise RuntimeError(proc.returncode)


def summary(rows):
    return {k:stats([r[k] for r in rows]) for k in rows[0]}


results = {}
with contextlib.ExitStack() as stack:
    engines = [stack.enter_context(engine(a.binary, a.shader, a.model))]
    if a.control_binary:
        engines.append(stack.enter_context(engine(a.control_binary, a.control_shader or a.shader, a.control_model or a.model)))
    rows = [[] for _ in engines]
    for i in range(a.trials + 2):
        order = range(len(engines))
        batches = [[] for _ in engines]
        for k, ids in enumerate(prompts):
            for j in (reversed(order) if (i + k) % 2 else order):
                batches[j].append(request(engines[j], ids))
        for j, batch in enumerate(batches):
            first, row = aggregate(batch)
            if gold is None:
                gold = first
            if i >= 2:
                rows[j].append(row)
            print(i, j, round(row['tps'], 2), round(row['pp_tps'], 2), file=sys.stderr, flush=True)
    if len(engines) == 2:
        results['control'] = summary(rows[1])
        for key, metric in [('gain_pct', 'tps'), ('prefill_gain_pct', 'pp_tps')]:
            results[key] = stats([100*(x[metric]/y[metric]-1) for x,y in zip(*rows)])
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
if a.record:
    with a.gold.open('x') as f:
        json.dump(gold, f)
print(json.dumps(dict(gate=True, faults_including_load=usage.ru_majflt,
                      cpu_s=usage.ru_utime+usage.ru_stime,
                      **summary(rows[0]), **results)))
