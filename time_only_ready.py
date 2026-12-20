"""Evaluate ready checkpoints during training, then finish pending cells."""
import time,json
from concurrent.futures import ProcessPoolExecutor
from time_only_train import OUT,ROOT,ALL,MODES,SEEDS,verify
from time_only_eval import evaluate

if __name__=='__main__':
    verify()
    ready=[]
    for mode in MODES:
        for seed in ALL:
            folder=ROOT/'v3_ckpts/randomized' if seed in SEEDS and mode!=MODES[3] else OUT
            meta=folder/f'{mode}_{seed}.json'
            if meta.exists():
                ready.append(json.loads(meta.read_text()))
    with ProcessPoolExecutor(4) as pool:
        for _ in pool.map(evaluate,ready):
            pass
    print('Ready checkpoints evaluated',flush=True)
