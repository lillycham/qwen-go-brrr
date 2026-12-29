"""Compare raw stdio replies from two builds on one GPU. Run from the repository root."""
import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='models/qwen35-4b-q4g64-mtp.qgb')
parser.add_argument('--binary', default='build/qgb_engine')
parser.add_argument('--shader', default='engine/shaders/qwen35.metal')
parser.add_argument('--control-binary', default='build/control')
parser.add_argument('--control-shader', default='build/control.metal')
args = parser.parse_args()
a, b, c = json.loads(Path('bench/prompts.json').read_text())
requests = [
    ('RUN 32 0 0 0', a),
    ('RUN 32 0 1 49152', b),
    ('RUN 32 0 2 0', c),
    ('RUN 32 0 3 32768', b),
    ('RUN 64 1 4 49152', a),
    ('RUN 32 1 7 49152', a + b),
    ('RUN 32 1 4 49152', a),
    ('RUN 6 0 7 2048', c),
    ('RUN_SAMP 32 0 4 49152 0.7 0.95 20 1234', b),
    ('RUN 48 0 4 49152', c * 20),
]


def replies(binary, shader):
    commands = ''.join(f"{cmd} {len(ids)} {' '.join(map(str, ids))}\n" for cmd, ids in requests)
    proc = subprocess.run([binary, '--shader', shader, '--model', args.model,
                           '--mode', 'serve-stdio', '--max-seq', '1024'],
                          input=commands, stdout=subprocess.PIPE, text=True, check=True, timeout=150)
    rows = [s.split() for s in proc.stdout.splitlines() if s.startswith('OK ')]
    if len(rows) != len(requests):
        raise ValueError(proc.stdout)
    return [row[1:3] + row[4:5] + row[6:9] + row[10:] for row in rows]


reference = replies(args.control_binary, args.control_shader)
candidate = replies(args.binary, args.shader)
for (cmd, _), old, new in zip(requests, reference, candidate):
    if old != new or len(new) != 6 + int(new[2]) or int(new[2]) == 0:
        raise ValueError((cmd, old, new))
    print(cmd, 'matched', new[2], 'tokens')
