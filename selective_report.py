"""Summarize A and compute the operational Phase B gate."""
import json
import statistics
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parent
path = root / 'results_selective_a.json'
if '--wait' in sys.argv:
    while not path.exists():
        time.sleep(15)
rows = json.loads(path.read_text())
assert len(rows) == 15
lines = ['# Selective persistence | Phase A', '',
         'One row per seed at n=24. Rates are fractions. Latency 65 means censored. '
         'The paired column requires old whole-sequence correctness at 32 and fresh new correctness at 96.',
         '', '|Model|Seed|Halt|S1 decay|S2 switch|Latency|Paired|S3 pulse 1 / 2|S4 damage|A1 plateau|A4 raw / centered|',
         '|---|---|---|---|---|---|---|---|---|---|---|']
gate = []
for row in rows:
    m = row['model']
    a = row['24']
    if not row['halt'] and m['method']=='jepa_fp_noisy':
        gate.append(a)
    sv = ' / '.join(f'{statistics.median(a[k]):.3f}' for k in ('raw_sv','projected_sv')) if a['kept'] else 'NA'
    lines.append(f"|{m['method']}|{m['seed']}|{row['halt']}|{a['decay']:.3f}|{a['switch']:.3f}|"
                 f"{a['latency']['median']}|{a['paired_success']}/{a['paired']}|"
                 f"{a['pulses'][0]:.3f} / {a['pulses'][1]:.3f}|{a['damage']:.3f}|{a.get('plateau','NA')}|{sv}|")
hits = sum(a['paired_success'] for a in gate)
total = sum(a['paired'] for a in gate)
trigger = len(gate)==3 and total>0 and 2*hits<total and all(a['switch']<.9 or a['latency']['median']>8 for a in gate)
lines += ['',f'Phase B functional gate = {trigger}. Raw noisy JEPA paired switches = {hits}/{total}.',
          '', 'See results_selective_a.json for n=32, recovery curves, pulse durations and reverse trials. '
          'Undefined reverse thresholds do not establish hysteresis. Matched-noise equivalence is untested. '
          'A4 estimates are local lower bounds. See SELECTIVE_PROTOCOL.md for the shift symmetry limitation.']
(root/'SELECTIVE_A_RESULTS.md').write_text('\n'.join(lines)+'\n')
print(lines[-3])
