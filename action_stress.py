"""Fresh, assumed spend-driven fatigue stress; frozen policy/evidence stay intact."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as st
from pathlib import Path

from baselines import Uniform, WindowedGreedy
from evaluate import interval
from policy import Policy
from simulation import World, load_data


class ActionWorld(World):
    def __init__(self, base_config, creatives, seed, action_config):
        super().__init__(base_config,creatives,seed)
        self.action = dict(action_config)
        for key in ('wear_per_1000_delivered','daily_retention','initial_wear','calendar_fatigue_multiplier'):
            value=self.action[key]
            if not math.isfinite(value) or value<0:
                raise ValueError('Fatigue parameters must be finite and nonnegative')
        if self.action['daily_retention']>1 or self.action['calendar_fatigue_multiplier']>1:
            raise ValueError('Retention and calendar multiplier must be at most one')
        self.wear=dict.fromkeys(self.ids,self.action['initial_wear'])
        self.next_day=base_config['start_day']
        self._action_parameters=None

    def parameters(self, day):
        if day!=self.next_day:
            raise ValueError('Action-world decisions must be sequential; future state is unavailable')
        if self._action_parameters is None:
            raw=super().parameters(day)
            undo_calendar=(self.config['fatigue_per_day']*(day-self.config['start_day'])*
                           (1-self.action['calendar_fatigue_multiplier']))
            self._action_parameters={c:(rate*math.exp(undo_calendar-self.wear[c]),cap)
                                     for c,(rate,cap) in raw.items()}
        return self._action_parameters

    def myopic(self, day):
        """Truth-aware optimum TODAY for capped linear returns, not over30days."""
        return World.clairvoyant(self,day)

    def step(self, day, shares):
        # Base step reads this morning's wear, then scores delivered spend.
        rows,expected=super().step(day,shares)
        self.wear={r['creative_id']:self.action['daily_retention']*self.wear[r['creative_id']]+
                   self.action['wear_per_1000_delivered']*r['spend']/1000 for r in rows}
        self.next_day+=1
        self._action_parameters=None
        return rows,expected


def run_policy(base, action, creatives, seed, name):
    world=ActionWorld(base,creatives,seed,action)
    factory={'B1':Uniform,'B2':WindowedGreedy,'Ours':Policy}.get(name)
    if factory is None and name!='TruthMyopic':
        raise ValueError('Unknown comparison')
    policy=factory(creatives,base['daily_budget'],seed) if factory else None
    history=[]
    totals={k:0.0 for k in ('revenue','spend','impressions','clicks','purchases','expected_revenue')}
    for day in range(base['start_day'],base['end_day']+1):
        visible=world.history(day,history)
        shares=policy.allocate(day,visible) if policy else world.myopic(day)
        if abs(sum(shares.values())-1)>1e-8:
            raise ValueError('Shares must sum to one')
        rows,expected=world.step(day,shares)
        history.extend(rows)
        for metric in totals:
            totals[metric]+=expected if metric=='expected_revenue' else sum(r[metric] for r in rows)
    return totals


def summarize(records, samples):
    names=('B1','B2','Ours','TruthMyopic')
    means={n:{k:st.mean(r['policies'][n][k] for r in records) for k in records[0]['policies'][n]}
           for n in names}
    comparisons={}
    for opponent in ('B1','B2','TruthMyopic'):
        delta=[r['policies']['Ours']['revenue']-r['policies'][opponent]['revenue'] for r in records]
        comparisons[opponent]={'mean_difference':st.mean(delta),'paired_95_interval':interval(delta,samples),
                               'relative_lift':st.mean(delta)/means[opponent]['revenue']}
    upper=st.mean(r['relaxed_expected_upper_bound'] for r in records)
    headroom=upper-means['B1']['expected_revenue']
    return {'mean_totals':means,'ours_vs':comparisons,'relaxed_expected_upper_bound':upper,
            'expected_relaxation_fraction':(means['Ours']['expected_revenue']-means['B1']['expected_revenue'])/headroom
            if headroom>1 else None,
            'oracle_limit':'TruthMyopic is not a horizon optimum. Upper bound relaxes action wear; expected rewards only.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='action_stress_config.json')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    action=json.loads(Path(args.config).read_text())
    if hashlib.sha256(Path(action['base_config']).read_bytes()).hexdigest()!=action['base_config_sha256']:
        raise ValueError('Base calibration changed')
    base=json.loads(Path(action['base_config']).read_text())
    frozen=json.loads(Path('evidence/freeze.json').read_text())['sha256']
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=v for p,v in frozen.items()):
        raise ValueError('Frozen policy/evaluation source changed')
    if any(hashlib.sha256((Path('data')/p).read_bytes()).hexdigest()!=v for p,v in base['input_sha256'].items()):
        raise ValueError('Historical inputs changed')
    creatives=load_data('creatives')
    seeds=list(range(action['start_seed'],action['start_seed']+action['seed_count']))
    records=[]
    relaxed=dict(action,**action['upper_bound_relaxation'])
    for seed in seeds:
        policies={n:run_policy(base,action,creatives,seed,n) for n in ('B1','B2','Ours','TruthMyopic')}
        bound=run_policy(base,relaxed,creatives,seed,'TruthMyopic')['expected_revenue']
        if any(m['expected_revenue']>bound+1e-7 for m in policies.values()):
            raise AssertionError('Relaxed expected bound violated')
        records.append({'seed':seed,'policies':policies,'relaxed_expected_upper_bound':bound})
    output={'experiment':'preregistered action-dependent fatigue stress','seeds':seeds,
            'bootstrap_samples':action['bootstrap_samples'],
            'interval_unit':'paired complete30dayrun, common exogenous RNGs; distinct policy-specific wear states',
            'frozen_sha256':frozen,'extension_sha256':{
                p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ('action_stress.py',args.config)},
            'summary':summarize(records,action['bootstrap_samples']),'runs':records}
    Path(args.output).write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(output['summary'],indent=2,sort_keys=True))


if __name__=='__main__':
    main()
