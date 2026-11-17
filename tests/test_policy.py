import copy
import csv
import math
import random
import time
import unittest

from policy import Policy


def creatives(n=50):
    return [{'creative_id': f'C{i:02}', 'format': 'story' if i%2 else 'static_image'} for i in range(n)]


def row(cid, day, revenue=100, spend=50):
    return dict(creative_id=cid, day=day, budget=50, spend=spend, impressions=4000,
                clicks=100, purchases=2, revenue=revenue)


class PolicyTests(unittest.TestCase):
    def assert_safe(self, shares, n=50):
        self.assertEqual(set(shares), {c['creative_id'] for c in creatives(n)})
        self.assertAlmostEqual(sum(shares.values()), 1, places=10)
        self.assertTrue(all(math.isfinite(s) and s >= .1/n-1e-10 for s in shares.values()))
        self.assertLessEqual(max(shares.values()), max(.12,1/n)+1e-10)

    def test_fallback_and_single_creative(self):
        for n in (1, 2, 50):
            p = Policy(creatives(n), 2000, 7)
            self.assert_safe(p.allocate(61, []), n)
            self.assert_safe(Policy(creatives(n), 2000, 7).allocate(61, None), n)

    def test_retries_skips_and_revised_history(self):
        h = [row(c, d) for c in ('C00','C01') for d in range(30, 60)]
        p = Policy(creatives(), 2000, 7)
        a = p.allocate(61, h)
        self.assert_safe(a)
        a['C00'] = -10
        revision = [dict(r, revenue=0) if r['creative_id']=='C00' else dict(r) for r in h]
        self.assertNotEqual(a, p.allocate(61, revision))
        self.assertEqual(p.allocate(61, h), p.allocate(61, revision))
        b = p.allocate(65, revision)
        self.assertEqual(b, Policy(creatives(), 2000, 7).allocate(65, revision))
        self.assertNotEqual(p.diagnostics['C00']['score'],
                            self._score(65, h, 'C00'))

    def _score(self, day, history, cid):
        p = Policy(creatives(), 2000, 7)
        p.allocate(day, history)
        return p.diagnostics[cid]['score']

    def test_bad_future_unknown_and_duplicate_rows(self):
        h = [row(f'C{i:02}', d, 40+i*2) for i in range(20) for d in range(35, 58)]
        original = copy.deepcopy(h)
        bad = [row('C00', 61, 1000000), row('ALIEN', 40), row('C00', 40, float('nan')),
               dict(row('C00', 40), spend=-1), dict(row('C00',40),creative_id=[]), {}, 'oops']
        a = Policy(creatives(), 2000, 1).allocate(61, h)
        b = Policy(creatives(), 2000, 2).allocate(61, list(reversed(h+h+bad)))
        self.assertEqual(a, b)
        self.assertEqual(h, original)
        self.assert_safe(b)
        conflict = row('C00', 40, 999)
        c = Policy(creatives(),2000,1).allocate(61,h+[conflict])
        d = Policy(creatives(),2000,1).allocate(61,[conflict]+list(reversed(h)))
        self.assertEqual(c,d)

    def test_cold_trials_taper(self):
        h = [row(f'C{i:02}', d) for i in range(40) for d in range(30, 60)]
        early = Policy(creatives(),2000,1).allocate(61,h)
        late = Policy(creatives(),2000,1).allocate(84,[dict(r,day=r['day']+23) for r in h])
        self.assertGreaterEqual(early['C49'], .01)
        self.assertLessEqual(early['C49'], .02+1e-10)
        self.assertAlmostEqual(late['C49'], .002)

    def test_sparse_caps_and_zero_revenue(self):
        for day in (61,84):
            h = [dict(row('C00',day-10),budget=100,spend=1,revenue=2),
                 dict(row('C00',day-9),budget=100,spend=1,revenue=2)]
            p = Policy(creatives(),2000,1)
            out = p.allocate(day,h)
            self.assert_safe(out)
            for cid in out:
                self.assertLessEqual(out[cid]*2000,p.diagnostics[cid]['cap']+1e-8)
            if day==84:
                self.assertIn('insufficient support',p.diagnostics['C49']['reason'])
        h = [row(f'C{i:02}',d,0) for i in range(50) for d in range(30,60)]
        self.assertEqual(set(Policy(creatives(),2000,1).allocate(61,h).values()),{.02})

    def test_no_unpromised_funnel_or_delivery_identities(self):
        p = Policy(creatives(),2000,1)
        h = [dict(row('C00',40),budget=40,spend=50,clicks=1,purchases=5)]
        self.assertEqual(len(p._rows(61,h)),1)

    def test_actual_csv_latency(self):
        with open('data/creatives.csv') as f:
            cs = list(csv.DictReader(f))
        with open('data/daily_reported.csv') as f:
            h = list(csv.DictReader(f))
        start = time.perf_counter()
        p = Policy(cs,2000,7)
        out = p.allocate(61,h)
        elapsed = time.perf_counter()-start
        self.assertLess(elapsed, 10)
        self.assertAlmostEqual(sum(out.values()),1)
        self.assertTrue(all(v>=0 for v in out.values()))

    def test_randomized_guardrails(self):
        generator=random.Random(53)
        for case in range(40):
            n=generator.choice([1,7,50]);day=generator.choice([61,75,84,90])
            cs=creatives(n)
            history=[]
            for _ in range(120):
                cid=generator.choice(cs)['creative_id']
                spend=generator.choice([0,1,20,100,500])
                r=dict(row(cid,generator.randint(day-40,day+2)),spend=spend,
                       revenue=spend*generator.random()*10)
                history.append(r)
            p=Policy(cs,2000,case)
            shares=p.allocate(day,history)
            self.assert_safe(shares,n)
            for cid in shares:
                if 'cap' in p.diagnostics[cid]:
                    self.assertLessEqual(shares[cid]*2000,p.diagnostics[cid]['cap']+1e-8)

    def test_default_ignores_format(self):
        cs=creatives()
        h=[row(f'C{i:02}',d,50+i) for i in range(40) for d in range(30,60)]
        changed=[dict(c,format='arbitrary_'+str(i)) for i,c in enumerate(cs)]
        self.assertEqual(Policy(cs,2000,1).allocate(61,h),Policy(changed,2000,1).allocate(61,h))


if __name__ == '__main__':
    unittest.main()
