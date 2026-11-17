"""Offline-only exogenous simulator. Policy never imports this module."""
from __future__ import annotations

import csv
import math
import random


def load_data(name):
    with open('data/'+name+'.csv',newline='') as f:
        rows = list(csv.DictReader(f))
    if name.startswith('daily'):
        for r in rows:
            for k in r:
                if k!='creative_id':
                    r[k] = float(r[k]) if k in ('budget','spend','revenue') else int(r[k])
    return rows


def rng(seed, namespace, day=0, cid=''):
    # Namespaced streams ensure policy choice/order cannot advance another arm's noise.
    return random.Random(f'{seed}:{namespace}:{day}:{cid}')


def poisson(lam, generator):
    if not math.isfinite(lam) or lam < 0:
        raise ValueError('Poisson mean must be finite and nonnegative')
    if lam >= 500:
        # Independent Poisson sums are exactly Poisson. Avoid exp(-lambda)
        # underflow in extreme skill/no-capacity worlds; no Gaussian substitute.
        pieces = math.ceil(lam/100)
        return sum(poisson(lam/pieces,generator) for _ in range(pieces))
    u, p, total, k = generator.random(), math.exp(-lam), math.exp(-lam), 0
    while u > total:
        k += 1
        p *= lam/k
        total += p
        if k > 2000:
            raise RuntimeError('Poisson inversion failed')
    return k


class World:
    def __init__(self, config, creatives, seed, scenario='base'):
        self.config, self.seed, self.scenario = config, seed, scenario
        self.ids = sorted(c['creative_id'] for c in creatives)
        self.reported = load_data('daily_reported')
        self.final = {(r['day'],r['creative_id']):r for r in load_data('daily_final')}
        self.base = {}
        for cid in self.ids:
            t = config['creatives'][cid]
            sigma = config['existing_creative_log_sigma'] if t['served'] else config['new_creative_log_sigma']
            rate = t['base_roas']
            if scenario=='broken_metadata' and not t['served']:
                unserved = [v['base_roas'] for v in config['creatives'].values() if not v['served']]
                rate = sum(unserved)/len(unserved)
            self.base[cid] = rate*math.exp(rng(seed,'skill',cid=cid).gauss(-sigma*sigma/2,sigma))
        ranked = sorted(self.ids,key=lambda c:(self.base[c],c))
        self.changed = {cid:self.base[other] for cid,other in zip(ranked,reversed(ranked))}
        self._parameters = {}

    def parameters(self, day):
        if day not in self._parameters:
            params = {}
            cfg = self.config
            for cid in self.ids:
                t = cfg['creatives'][cid]
                sigma = cfg['daily_log_sigma']
                skill = self.changed[cid] if self.scenario=='skill_reversal' and day>=cfg['skill_reversal_day'] else self.base[cid]
                fatigue = cfg['fatigue_per_day'] if self.scenario!='no_capacity_no_fatigue' else 0
                rate = skill*math.exp(-fatigue*(day-cfg['start_day']))*cfg['weekday_multiplier'][(day-1)%7]
                rate *= math.exp(rng(self.seed,'market',day,cid).gauss(-sigma*sigma/2,sigma))
                cap = t['capacity']*math.exp(rng(self.seed,'capacity',day,cid).gauss(0,cfg['capacity_log_sigma']))
                if self.scenario=='no_capacity_no_fatigue':
                    cap = cfg['unlimited_capacity']
                if self.scenario=='flat':
                    rate,cap = cfg['flat_roas'],cfg['unlimited_capacity']
                # Whole-dollar capacities preserve the <$1 delivery threshold
                # while making the oracle's continuous greedy fill exact.
                params[cid] = (rate,max(1,math.floor(cap)))
            self._parameters[day] = params
        return self._parameters[day]

    def history(self, day, future_final):
        # Initial call is exactly the reported export, not the final export.
        progress = min(1,max(0,(day-self.config['start_day'])/self.config['historical_revision_days']))
        visible = []
        for r in self.reported:
            if r['day'] >= day:
                continue
            f = self.final[(r['day'],r['creative_id'])]
            row = dict(r)
            row['revenue'] = round(r['revenue']+progress*(f['revenue']-r['revenue']),2)
            row['purchases'] = round(r['purchases']+progress*(f['purchases']-r['purchases']))
            visible.append(row)
        lag = self.config['long_lag_fractions'] if self.scenario=='long_lag' else self.config['lag_fractions']
        for r in future_final:
            if r['day'] >= day:
                continue
            age = day-r['day']
            fraction = 1 if self.scenario=='no_lag' else lag[min(age-1,len(lag)-1)]
            if (self.scenario=='outage' and self.config['outage_start_day']<=r['day']<=self.config['outage_end_day']
                    and day<self.config['outage_repair_day'] and
                    rng(self.seed,'outage',cid=r['creative_id']).random()<self.config['outage_probability']):
                fraction *= self.config['outage_fraction']
            row = dict(r)
            row['revenue'] = round(r['revenue']*fraction,2)
            row['purchases'] = round(r['purchases']*fraction)
            visible.append(row)
        return visible

    def clairvoyant(self, day):
        params = self.parameters(day)
        budget, remaining = self.config['daily_budget'], self.config['daily_budget']
        dollars = {cid:0.0 for cid in self.ids}
        for cid in sorted(self.ids,key=lambda c:(-params[c][0],c)):
            take = min(remaining,params[cid][1])
            dollars[cid] += take
            remaining -= take
        dollars[self.ids[0]] += remaining
        return {cid:v/budget for cid,v in dollars.items()}

    def step(self, day, shares):
        if any(c not in self.ids or not math.isfinite(v) or v<0 for c,v in shares.items()):
            raise ValueError('Bad simulator allocation')
        total = math.fsum(shares.values())
        rows, expected = [], 0
        for cid in self.ids:
            rate,capacity = self.parameters(day)[cid]
            allocated = (self.config['daily_budget']*shares.get(cid,0)/total if total else
                         self.config['daily_budget']/len(self.ids))
            # Rational $1 shares can land one ulp below $1 after normalization.
            if abs(allocated-1)<1e-10:
                allocated = 1.0
            if allocated < 1:
                allocated = 0
            spend = min(allocated,capacity)
            expectation = spend*rate
            expected += expectation
            t = self.config['creatives'][cid]
            impressions = round(spend*1000/t['cpm'])
            clicks = round(impressions*t['ctr'])
            purchases = poisson(expectation/self.config['aov'],rng(self.seed,'purchases',day,cid))
            sigma = self.config['aov_log_sigma']
            basket = self.config['aov']*math.exp(rng(self.seed,'aov',day,cid).gauss(-sigma*sigma/2,sigma))
            rows.append(dict(day=day,creative_id=cid,budget=allocated,spend=spend,
                impressions=impressions,clicks=clicks,purchases=purchases,revenue=round(purchases*basket,2)))
        return rows, expected
