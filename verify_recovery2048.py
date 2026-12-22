"""Recount serialized suffix traces independently of PyTorch."""
import json,gzip,csv,xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from hashlib import sha256
j=json.load(open('results_error_recovery.json'))
assert j['protocol']==sha256(Path('PREREG_error_recovery.md').read_bytes()).hexdigest()
for n in (12,24):
    ET.parse(f'RECOVERY_NORMS_n{n}.svg')
    for s in ['drift56','drift80','noise']:
        v=[r for r in j['counts'] if r['n']==n and r['source']==s]
        print(n,s,sum(r['eligible'] for r in v),sum(r['excluded'] for r in v))
with gzip.open('error_recovery_traces.json.gz','rt') as f:
    raw=json.load(f)
assert len(raw)==sum(bool(x) for x in j['audit'])==358
cnt=Counter()
for r in raw:
    assert len(r['idx'])==len(set(zip(r['src'],r['idx'])))
    for src,z,on,again in zip(r['src'],r['suffix_correct_hex'],r['onset'],r['again']):
        bits=f'{int(z,16):0256b}'
        ix=bits[:128].find('11111111')
        assert on==(-1 if ix<0 else ix+1)
        assert again==(ix>=0 and '00000000' in bits[ix+8:ix+136])
        cnt[r['n'],r['seed'],src,r['new'],r['arm']]+=1
for r in csv.DictReader(open('ERROR_RECOVERY_RESULTS.csv')):
    assert int(r['count'])==cnt[int(r['n']),int(r['seed']),dict(drift56=56,drift80=80,noise=0)[r['source']],int(r['condition']=='new'),r['arm']]
print('verified',sum(cnt.values()),'state-arm paths')
