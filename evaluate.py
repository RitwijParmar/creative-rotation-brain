"""Paired 30-day policy evaluation; seed is the replication/interval unit."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics as st
from pathlib import Path

from baselines import Uniform, WindowedGreedy
from policy import Policy
from simulation import World, load_data


def interval(values, samples=2000):
    generator = random.Random(271828)
    means = sorted(st.mean(generator.choices(values,k=len(values))) for _ in range(samples))
    return [means[int(.025*samples)],means[int(.975*samples)]]


def run(config, cs, seed, scenario, name):
    world = World(config,cs,seed,scenario)
    factories = {'B1':Uniform,'B2':WindowedGreedy,'Ours':Policy,
        'MatureNoFormat':lambda *a:Policy(*a,use_format=False,delay_mode='mature'),
        'CorrectedFormat':lambda *a:Policy(*a,use_format=True,delay_mode='correct'),
        'MatureFormat':lambda *a:Policy(*a,use_format=True,delay_mode='mature')}
    policy = factories[name](cs,2000,seed) if name!='Clairvoyant' else None
    final, totals = [], {k:0.0 for k in ('revenue','spend','impressions','clicks','purchases','expected_revenue')}
    for day in range(61,91):
        visible = world.history(day,final)
        shares = policy.allocate(day,visible) if policy else world.clairvoyant(day)
        if abs(sum(shares.values())-1)>1e-8:
            raise AssertionError('Budget shares do not sum to one')
        rows,expected = world.step(day,shares)
        final.extend(rows)
        for metric in totals:
            totals[metric] += expected if metric=='expected_revenue' else sum(r[metric] for r in rows)
    return totals


def summarize(records, names):
    out = {'mean_totals':{n:{m:st.mean(r[n][m] for r in records) for m in records[0][n]} for n in names}}
    comparisons = {}
    for base in ('B1','B2'):
        diffs = [r['Ours']['revenue']-r[base]['revenue'] for r in records]
        comparisons[base] = {'mean_difference':st.mean(diffs),'paired_95_interval':interval(diffs),
            'relative_lift':st.mean(diffs)/out['mean_totals'][base]['revenue']}
    out['ours_vs'] = comparisons
    denominator = st.mean(r['Clairvoyant']['revenue']-r['B1']['revenue'] for r in records)
    numerator = st.mean(r['Ours']['revenue']-r['B1']['revenue'] for r in records)
    expected_headroom = st.mean(r['Clairvoyant']['expected_revenue']-r['B1']['expected_revenue'] for r in records)
    out['headroom_fraction'] = numerator/denominator if denominator>1 and expected_headroom>1 else None
    out['clairvoyant_minus_B1'] = denominator
    for name in ('MatureNoFormat','CorrectedFormat','MatureFormat'):
        if name in names:
            diffs = [r[name]['revenue']-r['Ours']['revenue'] for r in records]
            out[name+'_minus_Ours'] = {'mean_difference':st.mean(diffs),'paired_95_interval':interval(diffs)}
    out['expected_reward_headroom_fraction'] = (
        st.mean(r['Ours']['expected_revenue']-r['B1']['expected_revenue'] for r in records)/expected_headroom
        if expected_headroom>1 else None)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite',choices=('dev','headline','stress'),default='headline')
    parser.add_argument('--output',required=True)
    parser.add_argument('--scenarios',nargs='+',choices=('base','no_lag','long_lag','outage',
                        'no_capacity_no_fatigue','broken_metadata','skill_reversal','flat'))
    args = parser.parse_args()
    config = json.loads(Path('sim_config.json').read_text())
    cs = load_data('creatives')
    seeds = list(range(20)) if args.suite=='dev' else list(range(1000,1100)) if args.suite=='headline' else list(range(2000,2040))
    scenarios = ['base'] if args.suite!='stress' else [
        'no_lag','long_lag','outage','no_capacity_no_fatigue','broken_metadata','skill_reversal','flat']
    if args.scenarios:
        scenarios = args.scenarios
    names = ['B1','B2','Ours','Clairvoyant']
    if args.suite!='headline':
        names += ['MatureNoFormat','CorrectedFormat','MatureFormat']
    out = {'suite':args.suite,'seeds':seeds,'bootstrap_samples':2000,
        'interval_unit':'paired complete 30-day run; conditional on simulator',
        'sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                  ('policy.py','baselines.py','simulation.py','sim_config.json','evaluate.py',
                   'scripts/calibrate.py')},'scenarios':{}}
    for scenario in scenarios:
        records = []
        for seed in seeds:
            records.append({n:run(config,cs,seed,scenario,n) for n in names})
        out['scenarios'][scenario] = {'summary':summarize(records,names),
                                    'runs':[dict(seed=s,policies=r) for s,r in zip(seeds,records)]}
        print(scenario,json.dumps(out['scenarios'][scenario]['summary'],sort_keys=True),flush=True)
    Path(args.output).write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
