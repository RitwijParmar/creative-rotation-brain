"""Exact brief baselines, using only the same visible history as the policy."""


class Uniform:
    def __init__(self, creatives, daily_budget, seed):
        self.ids = sorted(c['creative_id'] for c in creatives)

    def allocate(self, day, history):
        return {cid:1/len(self.ids) for cid in self.ids}


class WindowedGreedy(Uniform):
    def allocate(self, day, history):
        rows = [r for r in history if day-7 <= r['day'] < day and r['creative_id'] in self.ids]
        spend = sum(r['spend'] for r in rows)
        population = sum(r['revenue'] for r in rows)/spend if spend else 0
        totals = {cid:[0,0,0] for cid in self.ids}
        for r in rows:
            t = totals[r['creative_id']]
            t[0] += r['revenue']; t[1] += r['spend']; t[2] += r['impressions']
        rates = {cid:(r/s if s and im>=2000 else population) for cid,(r,s,im) in totals.items()}
        if len(self.ids) <= 5:
            raise ValueError('B2 comparison requires more than five creatives')
        top = set(sorted(self.ids,key=lambda c:(-rates[c],c))[:5])
        return {cid:.75/5 if cid in top else .25/(len(self.ids)-5) for cid in self.ids}
