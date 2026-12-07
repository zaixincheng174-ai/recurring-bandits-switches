"""Stationary Beta-Bernoulli TS on the original Tier 2 potential outcomes."""
import argparse
import base64
import json
import multiprocessing as mp
import time
import zlib
from pathlib import Path

import numpy as np
import exp_tier2_real_mab as t2

ROOT = Path(__file__).resolve().parent
STATIONARY = 'Stationary-TS'
ST_MINUS_TWO = 'stationary_minus_two_rate'
TWO_MINUS_ST = 'two_rate_minus_stationary'


def load_sources():
    return {ds: json.loads((ROOT / f'results_t2_{ds}.json').read_text())
            for ds in ('movielens','kuairec','ablations')}


def simulate(key):
    start = time.monotonic()
    env = t2.Batch(key,t2.TEST_SEEDS)
    rng = np.random.default_rng([34211,env.A,4])
    alpha = np.ones((env.n,env.A))
    beta = np.ones_like(alpha)
    for t in range(env.T):
        arm = rng.beta(alpha,beta).argmax(axis=1)
        reward = env.pull(t,arm)
        alpha[env.row,arm] += reward
        beta[env.row,arm] += 1-reward
    rows = []
    for i,seed in enumerate(t2.TEST_SEEDS):
        row = t2.count_row(env,i)
        actions = np.ascontiguousarray(env.actions[:,i],dtype=np.uint8)
        row.update(seed=seed,actions=base64.b64encode(zlib.compress(actions.tobytes())).decode(),
                   alpha=alpha[i].astype(int).tolist(),beta=beta[i].astype(int).tolist())
        rows.append(row)
    return key, {'rows':rows,'seconds':time.monotonic()-start}


def misspecification(sources):
    records = {}
    counts = {group:dict(win=0,inconclusive=0,loss=0) for group in ('5','8','combined')}
    for tag,case in sources['ablations']['cases'].items():
        dataset,m,_,_,_ = tag.split('/')
        base = sources[dataset]['cases'][tag]
        single = base['runs'][base['methods'][t2.SINGLE]]
        records[tag] = {}
        for name,run_id in case['methods'].items():
            if not name.startswith('miss/'):
                continue
            estimates = t2.compare(case['runs'][run_id],single)['regret']
            lo,hi = estimates['ci95']
            outcome = 'win' if hi<0 else 'loss' if lo>0 else 'inconclusive'
            counts[m][outcome] += 1
            counts['combined'][outcome] += 1
            records[tag][name] = dict(**estimates,outcome=outcome)
        assert len(records[tag])==9
    assert [sum(counts[g].values()) for g in ('5','8','combined')]==[36,36,72]
    return dict(comparator=t2.SINGLE,difference='budgeted two-rate minus validation-tuned single-rate total regret',
                counts=counts,cells=records)


def main(workers):
    start = time.monotonic()
    sources = load_sources()
    seeds = t2.TEST_SEEDS
    original = sources['movielens']
    assert original['test_seeds']==list(seeds) and original['streams']==sources['kuairec']['streams']
    t2.HORIZON = original['horizon']
    t2.SEED_INDEX = {s:i for i,s in enumerate(seeds)}
    t2.BOOT = np.random.default_rng(original['bootstrap_seed']).integers(len(seeds),size=(original['bootstrap_draws'],len(seeds)))
    t2.COINS = np.empty((len(seeds),t2.HORIZON,200),dtype=np.float32)
    for i,s in enumerate(seeds):
        np.random.default_rng([s,90013]).random(out=t2.COINS[i],dtype=np.float32)
    t2.MEANS = {(ds,int(m)):np.array(tab['means']) for ds in ('movielens','kuairec')
                for m,tab in sources[ds]['table']['tables'].items()}
    t2.PATHS = {}
    for tag,stream in original['streams'].items():
        m,l,mode,s = tag.split('/')
        if int(s) not in seeds:
            continue
        k = int(m),int(l),mode,int(s)
        durations,states = t2.make_stream(t2.HORIZON,int(l),int(m),int(s),mode)
        assert durations.tolist()==stream['durations'] and states.tolist()==stream['regimes']
        t2.PATHS[k] = np.repeat(states,durations).astype(np.uint8)
    tags = t2.cases()
    jobs = sorted(tags,key=lambda key:-key[2])
    outcomes = {}
    with mp.get_context('fork').Pool(workers) as pool:
        for key,run in pool.imap_unordered(simulate,jobs):
            tag = tags[key]
            case = sources[key[0]]['cases'][tag]
            two = case['runs'][case['methods'][t2.TWO]]
            outcomes[tag] = dict(run=run,
                stationary={f:t2.stat([row[f] for row in run['rows']]) for f in ('regret','late_regret')},
                two_rate={f:case['summary'][t2.TWO][f] for f in ('regret','late_regret')},
                contrasts={ST_MINUS_TWO:t2.compare(run,two),TWO_MINUS_ST:t2.compare(two,run)})
            print(f'{len(outcomes):2d}/26 {tag}',flush=True)
    result = dict(policy=STATIONARY,prior='independent Beta(1,1) per arm',test_seeds=seeds,
                  horizon=t2.HORIZON,policy_rng='PCG64([34211,A,4]); ten seed lanes in ascending order',
                  reward_tape='PCG64([held_out_seed,90013]), float32, C order, shape (100000,200)',
                  bootstrap_draws=original['bootstrap_draws'],bootstrap_seed=original['bootstrap_seed'],
                  cases={tag:outcomes[tag] for tag in tags.values()},
                  misspecification=misspecification(sources),cpu_only=True,cost_usd=0,workers=workers,
                  seconds=time.monotonic()-start)
    t2.old.write(ROOT/'results_t2_stationary_ts.json',result)
    print(f"completed {len(outcomes)} settings in {result['seconds']:.2f} seconds",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    main(parser.parse_args().workers)
