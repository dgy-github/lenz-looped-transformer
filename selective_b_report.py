"""Report per-seed functional diagnostics and S6 comparisons."""
import json
from statistics import mean, pstdev
from pathlib import Path

root = Path(__file__).resolve().parent
rows = [r for r in json.loads((root/'results_selective_a.json').read_text())
        if r['model']['method']=='jepa_fp_noisy']
rows += json.loads((root/'results_selective_b.json').read_text())
assert len(rows)==24
out = ['# Migration curriculum on prefix XOR', '',
       'Three training seeds, 512 inputs per length. Negative decay means improvement. '
       'Latency 65 indicates failure to reach eight consecutive correct steps by the horizon. '
       'Paired counts condition on a correct old sequence at 32 and a correct fresh new sequence at 96.',
       '', 'All new arms have eight extra steps per batch. The reference is the published four-step '
       'hold model. Its compute budget is smaller. For the training pulse d=8, the final anchor is still flipped. '
       'Only d=4 reverts before the migration loss.']
for n in ('24','32'):
    out.extend(['',f'## Length {n}', '', '|Model|Seed|Halt|Hold32|Decay|Switch|Latency|Paired|Pulse 1 / 2|Damage|',
                '|---|---|---|---|---|---|---|---|---|---|'])
    for r in rows:
        a = r[n]
        m = r['model']
        out.append(f"|{m['method']}|{m['seed']}|{r['halt']}|{a['hold32']:.3f}|{a['decay']:.3f}|"
                   f"{a['switch']:.3f}|{a['latency']['median']}|{a['paired_success']}/{a['paired']}|"
                   f"{a['pulses'][0]:.3f} / {a['pulses'][1]:.3f}|{a['damage']:.3f}|")
out.extend(['','## Raw n=24 comparison',''])
def values(m,k):
    return [r['24'][k] for r in rows if r['model']['method']==m and not r['halt']]
joint,ref,ce = 'hold_plus_migration','jepa_fp_noisy','ce_migration'
for m in (ref,joint,'migration_only',ce):
    scores = values(m,'switch')
    out.append(f"- {m} switch {mean(scores):.4f} ± {pstdev(scores):.4f}, decay {mean(values(m,'decay')):.4f}")
gain = mean(values(joint,'switch'))-mean(values(ref,'switch'))
threshold = 2*max(pstdev(values(m,'switch')) for m in (ref,joint))
out.extend(['',f"S6 switch gain {gain:.4f} against threshold {threshold:.4f}. "
            f"Additional decay {mean(values(joint,'decay'))-mean(values(ref,'decay')):.4f}. "
            f"Switch difference vs CE {mean(values(joint,'switch'))-mean(values(ce,'switch')):.4f}.",
            '', 'No ten-seed confirmation. Interpret high switch scores alongside hold accuracy and paired coverage.'])
(root/'SELECTIVE_B_RESULTS.md').write_text('\n'.join(out)+'\n',encoding='utf8')
