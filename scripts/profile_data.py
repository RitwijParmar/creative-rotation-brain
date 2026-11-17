"""Read-only, standard-library historical diagnostics. Run from repository root."""
import csv
import hashlib
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def read(name):
    with open(Path('data') / (name + '.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    if name.startswith('daily'):
        for r in rows:
            for k in r:
                if k != 'creative_id':
                    r[k] = float(r[k]) if k in ('budget', 'spend', 'revenue') else int(r[k])
    return rows


def ratio(rows, numerator='revenue', denominator='spend'):
    den = sum(r[denominator] for r in rows)
    return sum(r[numerator] for r in rows) / den if den else 0.0


def mean(xs):
    return st.mean(xs) if xs else None


def correlation(x, y):
    mx, my = st.mean(x), st.mean(y)
    den = math.sqrt(sum((v-mx)**2 for v in x) * sum((v-my)**2 for v in y))
    return sum((a-mx)*(b-my) for a, b in zip(x, y)) / den if den else 0


def profile():
    cs, reported, final, competitors = [read(n) for n in
        ('creatives', 'daily_reported', 'daily_final', 'competitor_launches')]
    meta = {c['creative_id']: c for c in cs}
    rp = {(r['day'], r['creative_id']): r for r in reported}
    fp = {(r['day'], r['creative_id']): r for r in final}
    assert len(rp) == len(reported) and len(fp) == len(final) and rp.keys() == fp.keys()
    out = {'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(Path('data').glob('*.csv'))}}
    out['shape'] = {'creatives': len(cs), 'served': len({r['creative_id'] for r in final}),
                    'paired_rows': len(rp), 'competitor_events': len(competitors)}
    out['revisions'] = {}
    for k in ('budget', 'spend', 'impressions', 'clicks', 'purchases', 'revenue'):
        differences = [fp[key][k] - r[k] for key, r in rp.items()]
        out['revisions'][k] = {'changed_rows': sum(d != 0 for d in differences),
                               'decreases': sum(d < 0 for d in differences),
                               'reported_total': sum(r[k] for r in reported),
                               'final_total': sum(r[k] for r in final)}
    out['reported_fraction_by_snapshot_age'] = []
    for age in range(0, 10):
        keys = [key for key in rp if 60-key[0] == age]
        out['reported_fraction_by_snapshot_age'].append({'age_at_end60': age,
            'revenue': sum(rp[k]['revenue'] for k in keys) / sum(fp[k]['revenue'] for k in keys),
            'purchases': sum(rp[k]['purchases'] for k in keys) / sum(fp[k]['purchases'] for k in keys)})
    out['revenue_revision_days'] = []
    for day in range(1, 61):
        keys = [k for k in rp if k[0] == day]
        changed = [k for k in keys if rp[k]['revenue'] != fp[k]['revenue']]
        if changed:
            out['revenue_revision_days'].append({'day': day, 'changed_rows': len(changed),
                'reported_over_final': sum(rp[k]['revenue'] for k in keys)/sum(fp[k]['revenue'] for k in keys),
                'affected_ids': [k[1] for k in changed]})
    out['delivery'] = {'spend_over_budget': ratio(final, 'spend', 'budget'),
        'overspend_rows': sum(r['spend'] > r['budget'] + .02 for r in final),
        'zero_spend_rows': sum(r['spend'] == 0 for r in final)}
    out['by_budget'] = []
    for lo, hi in [(0, 25), (25, 50), (50, 100), (100, 200), (200, 10000)]:
        rows = [r for r in final if lo <= r['budget'] < hi]
        out['by_budget'].append({'range': [lo, hi], 'rows': len(rows),
            'delivery': ratio(rows, 'spend', 'budget'), 'roas': ratio(rows)})
    out['by_creative_age'] = []
    for lo, hi in [(0, 7), (7, 14), (14, 28), (28, 42), (42, 61)]:
        rows = [r for r in final if lo <= r['day']-int(meta[r['creative_id']]['launch_day']) < hi]
        out['by_creative_age'].append({'range': [lo, hi], 'rows': len(rows), 'roas': ratio(rows)})
    out['by_weekday'] = [{'weekday_Mon0': d, 'roas': ratio([r for r in final if (r['day']-1)%7 == d])}
                         for d in range(7)]
    # Within-creative paired early/late comparison avoids changing creative mix,
    # but still confounds budget, calendar, selection and age. Descriptive only.
    early_late = []
    for cid in sorted(meta):
        rows = [r for r in final if r['creative_id'] == cid]
        if not rows:
            continue
        launch = int(meta[cid]['launch_day'])
        a = [r for r in rows if r['day'] < launch+7]
        b = [r for r in rows if launch+21 <= r['day'] < launch+28]
        if len(a) == len(b) == 7:
            early_late.append(ratio(b) / max(ratio(a), 1e-9))
    out['paired_age_21_27_over_0_6'] = {'n': len(early_late), 'median': st.median(early_late),
        'fraction_declining': sum(v < 1 for v in early_late)/len(early_late)}
    # Predict each creative's first seven final days from other creatives only.
    # LOO is a screening diagnostic, not blind evaluation or evidence of causality.
    targets = []
    for c in cs:
        if not c['launch_day']:
            continue
        rows = [r for r in final if r['creative_id'] == c['creative_id'] and
                r['day'] < int(c['launch_day'])+7]
        assert len(rows) == 7, 'First-week screening requires seven complete rows'
        targets.append((c, ratio(rows)))
    cold = {}
    for feature in ('format', 'hook_type', 'text_length'):
        errors, base_errors, predictions = [], [], []
        def value(c):
            return len(c['primary_text'].split()) >= 30 if feature == 'text_length' else c[feature]
        for c, y in targets:
            train = [(o, z) for o, z in targets if o['creative_id'] != c['creative_id']]
            base = mean([z for o, z in train])
            group = [z for o, z in train if value(o) == value(c)]
            pred = (sum(group)+4*base)/(len(group)+4)
            predictions.append(pred)
            errors.append(abs(y-pred)); base_errors.append(abs(y-base))
        cold[feature] = {'n': len(errors), 'mae': mean(errors), 'pooled_mae': mean(base_errors),
            'relative_mae_reduction': 1-mean(errors)/mean(base_errors),
            'prediction_target_correlation': correlation(predictions, [y for c,y in targets])}
    out['cold_start_leave_creative_out_first7days'] = cold
    # Chronological final-label screening; margin14 additionally withholds a
    # seven-day maturation period. Neither reconstructs all historic snapshots.
    for margin in (7, 14):
        temporal = {}
        for feature in ('format', 'hook_type', 'text_length'):
            errors, base_errors = [], []
            for c, y in targets:
                train = [(o, z) for o, z in targets if
                         (int(o['launch_day'])+margin < int(c['launch_day']) if margin == 7 else
                          int(o['launch_day'])+margin <= int(c['launch_day']))]
                if len(train) < 8:
                    continue
                base = mean([z for o, z in train])
                value = lambda o: len(o['primary_text'].split()) >= 30 if feature == 'text_length' else o[feature]
                group = [z for o, z in train if value(o) == value(c)]
                pred = (sum(group)+4*base)/(len(group)+4)
                errors.append(abs(y-pred)); base_errors.append(abs(y-base))
            temporal[feature] = {'n': len(errors), 'mae': mean(errors), 'pooled_mae': mean(base_errors),
                'relative_mae_reduction': 1-mean(errors)/mean(base_errors)}
        out['cold_start_temporal_first7days' + ('_maturity14' if margin == 14 else '')] = temporal
    out['cold_start_feature_values'] = {}
    for feature in ('format', 'hook_type', 'text_length'):
        groups = defaultdict(list)
        for c, y in targets:
            key = str(len(c['primary_text'].split()) >= 30) if feature == 'text_length' else c[feature]
            groups[key].append(y)
        out['cold_start_feature_values'][feature] = {k: {'n': len(v), 'mean_first7_roas': mean(v)}
                                                    for k,v in sorted(groups.items())}
    # Difference-in-differences: matching format+hook versus all nonmatches,
    # same established creatives before/after each meta launch. Shifted events
    # expose calendar/age artifacts; overlapping events are not independent.
    events = {}
    for shift in (0, -14, 14):
        effects = []
        for e in competitors:
            if e['platform'] != 'meta':
                continue
            day = int(e['day'])+shift
            if day < 8 or day > 54:
                continue
            sets = []
            for matching in (True, False):
                ids = {c['creative_id'] for c in cs if c['launch_day'] and int(c['launch_day']) <= day-7 and
                       ((c['format']==e['format'] and c['hook_type']==e['hook_type']) == matching)}
                before = [r for r in final if r['creative_id'] in ids and day-7 <= r['day'] < day]
                after = [r for r in final if r['creative_id'] in ids and day <= r['day'] < day+7]
                if not before or not after or not ratio(before):
                    break
                sets.append(ratio(after)/ratio(before)-1)
            if len(sets) == 2:
                effects.append(sets[0]-sets[1])
        events[str(shift)] = {'n': len(effects), 'mean_relative_change_difference': mean(effects),
                             'individual_effects': effects}
    out['competitor_meta_format_hook_event_and_shift_placebos'] = events
    return out


if __name__ == '__main__':
    print(json.dumps(profile(), indent=2, sort_keys=True, allow_nan=False))
