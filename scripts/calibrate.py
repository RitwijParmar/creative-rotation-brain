"""Offline calibration only. Writes simulator truth; never used by the policy."""
import json
import math
import statistics as st
from pathlib import Path

from profile_data import profile, read, ratio


def calibrate():
    cs, rows = read('creatives'), read('daily_final')
    diagnostics = profile()
    first = []
    for c in cs:
        if c['launch_day']:
            rs = [r for r in rows if r['creative_id']==c['creative_id'] and
                  r['day'] < int(c['launch_day'])+7]
            first.append((c['format'],ratio(rs)))
    pooled = st.mean(v for _,v in first)
    priors = {}
    for fmt in sorted({c['format'] for c in cs}):
        group = [v for f,v in first if f==fmt]
        priors[fmt] = (sum(group)+4*pooled)/(len(group)+4)
    residual_sigma = st.stdev(math.log(max(v,.01)/priors[f]) for f,v in first)
    truth = {}
    for c in cs:
        rs = [r for r in rows if r['creative_id']==c['creative_id']]
        recent = [r for r in rs if r['day']>=40]
        under = [r['spend'] for r in rs if r['budget']>=1 and r['spend']<.95*r['budget']]
        truth[c['creative_id']] = {
            'served': bool(rs),
            'base_roas': ratio(recent) if recent else priors[c['format']],
            'capacity': st.median(under) if under else max(250,max((r['spend'] for r in rs),default=0)*1.25),
            'capacity_source': 'median_underfilled_spend' if under else 'assumed_lower_bound_extension',
            'cpm': ratio(rs,'spend','impressions')*1000 if rs else ratio(rows,'spend','impressions')*1000,
            'ctr': ratio(rs,'clicks','impressions') if rs else ratio(rows,'clicks','impressions')}
    weekday = diagnostics['by_weekday']
    avg = st.mean(x['roas'] for x in weekday)
    return {'schema_version':1, 'input_sha256':diagnostics['sha256'], 'daily_budget':2000,
        'start_day':61,'end_day':90,'creatives':truth,
        'aov':ratio(rows,'revenue','purchases'),
        'weekday_multiplier':[x['roas']/avg for x in weekday],
        'fatigue_per_day':-math.log(diagnostics['paired_age_21_27_over_0_6']['median'])/21,
        'lag_fractions':[x['revenue'] for x in diagnostics['reported_fraction_by_snapshot_age'][:8]],
        'new_creative_log_sigma':min(.8,max(.15,residual_sigma)),
        'existing_creative_log_sigma':.15, 'daily_log_sigma':.15,'aov_log_sigma':.20,
        'capacity_log_sigma':.08, 'flat_roas':1.5,
        'historical_revision_days':7, 'skill_reversal_day':75,
        'outage_start_day':70, 'outage_end_day':74, 'outage_repair_day':83,
        'outage_probability':.35, 'outage_fraction':.1, 'unlimited_capacity':1e9,
        'long_lag_fractions':[.15,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.92,.94,.96,.98,1],
        'notes':[
            'Observational fit, not identification: budgets and launch timing were selected by a buyer.',
            'Recent ROAS fits final days40-60; new arms sample early format-conditioned skill.',
            'Unknown capacity and lognormal noise magnitudes are assumptions, not measured causal parameters.',
            'Fatigue is exogenous calendar decay; actions do not alter future skill/capacity.',
            'Historical revisions interpolate between supplied snapshots over days61-68; past as-of states are unavailable.',
            'Expected-revenue clairvoyant knows latent skill/capacity/day shocks, not purchase/AOV noise.'
        ]}


if __name__ == '__main__':
    Path('sim_config.json').write_text(json.dumps(calibrate(),indent=2,sort_keys=True)+'\n')
