"""Deterministic budget policy. Runtime inputs only; no files, network or simulator."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict


class Policy:
    def __init__(self, creatives: list[dict], daily_budget: float, seed: int,
                 *, use_format: bool = False, delay_mode: str = 'correct'):
        self.meta = {c['creative_id']: dict(c) for c in creatives
                     if isinstance(c, dict) and isinstance(c.get('creative_id'), str)}
        self.ids = sorted(self.meta)
        if not self.ids or not math.isfinite(daily_budget) or daily_budget <= 0:
            raise ValueError('Need creatives and a finite positive daily budget')
        if delay_mode not in ('mature', 'correct'):
            raise ValueError('Unknown delay mode')
        self.budget = daily_budget
        self.use_format, self.delay_mode = use_format, delay_mode
        self._cache = {}
        self.diagnostics = {}

    def _rows(self, day, history):
        """Invalid rows disappear; conflicting duplicate keys disappear together."""
        rows, conflicts = {}, set()
        if not isinstance(history, list):
            return []
        for raw in history:
            if (not isinstance(raw, dict) or not isinstance(raw.get('creative_id'), str)
                    or raw['creative_id'] not in self.meta):
                continue
            try:
                values = [float(raw[k]) for k in
                          ('day', 'budget', 'spend', 'impressions', 'clicks', 'purchases', 'revenue')]
                if not all(math.isfinite(x) and x >= 0 for x in values):
                    continue
                d, budget, spend, impressions, clicks, purchases, revenue = values
                if d != int(d) or not 1 <= d < day:
                    continue
                key = (int(d), raw['creative_id'])
                row = dict(zip(('day', 'budget', 'spend', 'impressions', 'clicks', 'purchases', 'revenue'), values))
                row['creative_id'] = key[1]
                if key in rows and rows[key] != row:
                    conflicts.add(key)
                rows[key] = row
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        return [rows[k] for k in sorted(rows) if k not in conflicts]

    def allocate(self, day: int, history: list[dict]) -> dict[str, float]:
        if isinstance(day, bool) or not isinstance(day, int) or day < 1:
            raise ValueError('day must be a positive integer')
        if day in self._cache:
            shares, info = self._cache[day]
            self.diagnostics = {k: dict(v) for k, v in info.items()}
            return dict(shares)
        rows = self._rows(day, history)
        n, budget = len(self.ids), self.budget
        floor = budget * .10 / n
        hard_cap = max(budget * .12, budget / n)
        by = defaultdict(list)
        for row in rows:
            by[row['creative_id']].append(row)
        # Exact reporting curves are unidentified. Default correction is coarse;
        # mature-only learning remains an explicit robustness comparison.
        eligible = [r for r in rows if day-28 <= r['day'] < day and
                    (self.delay_mode == 'correct' or day-r['day'] >= 8)]
        lag = (1.0, .4, .6, .8, .85, .9, .96, .98)

        def adjusted(r):
            age = int(day-r['day'])
            factor = lag[age] if self.delay_mode == 'correct' and age < len(lag) else 1.0
            return r['revenue']/factor

        total_spend = sum(r['spend'] for r in eligible)
        if total_spend <= 0 or sum(adjusted(r) for r in eligible) <= 0:
            shares = {cid: 1/n for cid in self.ids}
            info = {cid: {'reason': 'uniform: no usable recent outcomes', 'dollars': budget/n}
                    for cid in self.ids}
        else:
            pooled = sum(adjusted(r) for r in eligible)/total_spend
            # A prior uses fully mature first weeks, grouped only by format.
            # Equal-creative targets match the historical cold-start diagnostic.
            first_week = []
            for cid, rs in by.items():
                start = rs[0]['day']
                week = [r for r in rs if r['day'] < start+7]
                spend = sum(r['spend'] for r in week)
                if len(week) == 7 and day-(start+6) >= 8 and spend > 0:
                    first_week.append((self.meta[cid].get('format'),
                                       sum(r['revenue'] for r in week)/spend))
            early_pool = statistics.mean(v for _, v in first_week) if first_week else pooled
            amounts, caps, info, mature_ids = {}, {}, {}, set()
            for cid in self.ids:
                group = [v for fmt, v in first_week if fmt == self.meta[cid].get('format')]
                prior = (sum(group)+4*early_pool)/(len(group)+4) if self.use_format else early_pool
                prior = min(max(prior, .5*early_pool), 2*max(early_pool, .01))
                rs = [r for r in eligible if r['creative_id'] == cid]
                w = [(r, 2**(-(day-r['day'])/10)) for r in rs]
                spend = sum(r['spend']*a for r, a in w)
                revenue = sum(min(adjusted(r), r['spend']*max(8, pooled*4))*a for r, a in w)
                rate = (revenue+150*prior)/(spend+150)
                recent = [r for r in by[cid] if r['day'] >= day-21]
                under = [r['spend'] for r in recent if r['budget'] >= 1 and
                         r['spend'] < .95*r['budget']]
                cap = min(hard_cap, max(floor, statistics.median(under)*1.05)) if under else hard_cap
                immature = not any(day-r['day'] >= 8 and r['spend'] > 0 for r in by[cid])
                if not immature:
                    mature_ids.add(cid)
                lifetime_spend = sum(r['spend'] for r in by[cid])
                trial = immature and lifetime_spend < 100 and day <= 83
                if immature:
                    cap = min(cap, budget*.02 if day <= 83 else floor)
                amounts[cid] = min(cap, max(floor, budget*.01 if trial else floor))
                caps[cid] = cap
                info[cid] = {'score': rate, 'prior': prior, 'weighted_spend': spend,
                             'cap': cap, 'reason': 'cold trial' if trial else
                             ('awaiting mature outcomes' if immature else
                              ('shrunk delay-corrected return' if self.delay_mode=='correct' else 'shrunk mature return'))}
            if sum(caps.values()) < budget:
                for cid in mature_ids:
                    caps[cid] = hard_cap
                    info[cid]['cap'] = hard_cap
                    info[cid]['reason'] += '; delivery estimate relaxed for budget coverage'
            if sum(caps.values()) < budget-1e-8:
                # Full allocation and hard concentration take precedence when
                # sparse input makes the cold taper impossible. Say so explicitly.
                caps = {cid: budget/n for cid in self.ids}
                amounts = dict(caps)
                for cid in self.ids:
                    info[cid]['cap'] = budget/n
                    info[cid]['reason'] = 'uniform: insufficient support for cold caps'
            remaining = budget-sum(amounts.values())
            for cid in sorted(self.ids, key=lambda c: (-info[c]['score'], c)):
                take = min(remaining, max(0, caps[cid]-amounts[cid]))
                amounts[cid] += take
                remaining -= take
            shares = {cid: amounts[cid]/budget for cid in self.ids}
            for cid in self.ids:
                info[cid]['dollars'] = amounts[cid]
        # Isolate cached data from caller mutation and make same-day retries safe.
        self._cache[day] = (dict(shares), {k: dict(v) for k, v in info.items()})
        self.diagnostics = {k: dict(v) for k, v in info.items()}
        return dict(shares)
