"""Offline buyer overrides. No ad API; never imported by the evaluated Policy."""
from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal, InvalidOperation
from fractions import Fraction


class InfeasibleOverride(ValueError):
    pass


def _number(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a number')
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError('Expected a finite nonnegative number') from exc
    if not number.is_finite() or number < 0:
        raise ValueError('Expected a finite nonnegative number')
    return Fraction(number)


def _cents(value):
    cents = _number(value)*100
    if cents.denominator != 1:
        raise ValueError('Dollar amounts must have exact cent precision')
    return int(cents)


def _dollars(cents):
    sign = '-' if cents < 0 else ''
    cents = abs(cents)
    return f'{sign}{cents//100}.{cents%100:02d}'


def _apportion(remaining, weights, cap):
    """Exact capped proportional allocation, then deterministic largest remainders."""
    active, amounts = sorted(weights), {}
    while active:
        total = sum(weights[c] for c in active)
        effective = {c:weights[c] if total else Fraction(1) for c in active}
        denominator = total if total else len(active)
        ideal = {c:remaining*effective[c]/denominator for c in active}
        saturated = [c for c in active if ideal[c] >= cap]
        if saturated:
            for c in saturated:
                amounts[c] = cap
                remaining -= cap
            active = [c for c in active if c not in amounts]
            continue
        base = {c:int(ideal[c]) for c in active}
        extra = remaining-sum(base.values())
        order = sorted(active,key=lambda c:(-(ideal[c]-base[c]),c))
        for c in order[:extra]:
            base[c] += 1
        amounts.update(base)
        return amounts
    if remaining:
        raise InfeasibleOverride('Not enough unlocked capacity')
    return amounts


def review_allocation(creative_ids, proposed_shares, locks_dollars=None,
                      excluded=(), *, daily_budget='2000.00'):
    """Hard locks/exclusions supersede exploration floors; the 12% cap stays hard."""
    if isinstance(creative_ids,str):
        raise ValueError('creative_ids must contain unique nonempty strings')
    ids = list(creative_ids)
    if not ids or not all(isinstance(c,str) and c for c in ids) or len(set(ids))!=len(ids):
        raise ValueError('creative_ids must contain unique nonempty strings')
    ids = sorted(ids)
    known = set(ids)
    locks_dollars = {} if locks_dollars is None else locks_dollars
    if not isinstance(proposed_shares,dict) or not isinstance(locks_dollars,dict):
        raise ValueError('Shares and locks must be objects')
    if isinstance(excluded,str):
        raise ValueError('excluded must contain creative IDs')
    excluded = list(excluded)
    if not all(isinstance(c,str) for c in excluded):
        raise ValueError('excluded must contain creative IDs')
    excluded = set(excluded)
    if (set(proposed_shares)|set(locks_dollars)|excluded)-known:
        raise ValueError('Unknown creative ID')
    budget = _cents(daily_budget)
    if budget <= 0:
        raise ValueError('Budget must be positive')
    cap = budget*12//100
    weights = {c:_number(proposed_shares.get(c,0)) for c in ids}
    locks = {c:_cents(v) for c,v in locks_dollars.items()}
    if any(v > cap for v in locks.values()):
        raise InfeasibleOverride('A locked amount exceeds the hard 12% concentration cap')
    if any(locks.get(c,0)>0 for c in excluded):
        raise InfeasibleOverride('A positive lock conflicts with an exclusion')
    remaining = budget-sum(locks.values())
    if remaining < 0:
        raise InfeasibleOverride('Locked amounts exceed the daily budget')
    free = {c:weights[c] for c in ids if c not in locks and c not in excluded}
    if remaining > len(free)*cap:
        raise InfeasibleOverride('Not enough unlocked, non-excluded capacity for the remaining budget')
    cents = dict.fromkeys(ids,0)
    cents.update(locks)
    cents.update(_apportion(remaining,free,cap))
    # Display the original normalized proposal, without applying the 12% cap,
    # using the same cent-conserving apportionment as the reviewed allocation.
    proposal = _apportion(budget,weights,budget)
    rows = {}
    for c in ids:
        displayed = proposal[c]
        reason = ('excluded' if c in excluded else 'locked' if c in locks else
                  'hard cap' if cents[c]==cap else
                  'unchanged' if cents[c]==displayed else 'redistributed')
        rows[c] = {'proposed_dollars':_dollars(displayed),'final_dollars':_dollars(cents[c]),
                   'change_dollars':_dollars(cents[c]-displayed),'reason':reason}
    assert sum(cents.values())==budget and all(0<=v<=cap for v in cents.values())
    assert all(cents[c]==v for c,v in locks.items()) and all(cents[c]==0 for c in excluded)
    return {'status':'ok','budget_dollars':_dollars(budget),'hard_cap_dollars':_dollars(cap),
            'allocations':rows,'shares':{c:cents[c]/budget for c in ids},
            'delivery_warnings':[c for c in ids if 0<cents[c]<100]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',required=True)
    parser.add_argument('--creatives',default='data/creatives.csv')
    args=parser.parse_args()
    try:
        with open(args.creatives,newline='') as f:
            ids=[r['creative_id'] for r in csv.DictReader(f)]
        with open(args.request) as f:
            request=json.load(f,parse_float=Decimal)
        if not isinstance(request,dict) or set(request)-{'proposed_shares','locks_dollars','excluded'}:
            raise ValueError('Expected proposed_shares, optional locks_dollars and excluded')
        result=review_allocation(ids,request['proposed_shares'],request.get('locks_dollars'),request.get('excluded',[]))
    except InfeasibleOverride as exc:
        print(json.dumps({'status':'infeasible','error':str(exc)},sort_keys=True))
        return 2
    except (ValueError,TypeError,KeyError,OSError) as exc:
        print(json.dumps({'status':'invalid_input','error':str(exc)},sort_keys=True))
        return 2
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
