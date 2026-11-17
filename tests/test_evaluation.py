import builtins
import copy
import itertools
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from baselines import Uniform, WindowedGreedy
from evaluate import interval, run, summarize
from policy import Policy
from simulation import World, load_data, poisson, rng
from test_policy import creatives, row


class BaselineTests(unittest.TestCase):
    def test_exact_B1_B2_threshold_window_and_ties(self):
        cs = creatives()
        self.assertEqual(set(Uniform(cs,2000,1).allocate(61,[]).values()),{.02})
        h = [dict(row(f'C{i:02}',60,200 if 1<=i<=5 else 100,100),
                  budget=100,impressions=2000) for i in range(50)]
        h[0].update(revenue=1000,impressions=1999)
        h += [row('C49',53,100000),row('C48',61,100000)]
        p = WindowedGreedy(cs,2000,1)
        a = p.allocate(61,h)
        self.assertEqual({c for c,v in a.items() if v==.15},{f'C{i:02}' for i in range(1,6)})
        self.assertEqual(a['C00'],.25/45)
        h[0]['impressions']=2000
        b=p.allocate(61,h)
        self.assertEqual({c for c,v in b.items() if v==.15},{f'C{i:02}' for i in range(5)})
        self.assertAlmostEqual(sum(b.values()),1)
        # No history: all rates tie; stable IDs decide the top five.
        self.assertEqual(p.allocate(61,[]),b)

    def test_zero_spend_uses_pooled_rate(self):
        cs=creatives()
        h=[dict(row('C00',60,1000,0),impressions=10000)]
        a=WindowedGreedy(cs,2000,0).allocate(61,h)
        self.assertEqual({c for c,v in a.items() if v==.15},{f'C{i:02}' for i in range(5)})


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads(Path('sim_config.json').read_text())
        cls.cs=load_data('creatives')

    def test_start_snapshot_revisions_and_no_future(self):
        w=World(self.config,self.cs,12)
        initial=w.history(61,[])
        self.assertEqual(initial,load_data('daily_reported'))
        final=load_data('daily_final')
        self.assertEqual(w.history(68,[]),final)
        shares={c['creative_id']:.02 for c in self.cs}
        rows,_=w.step(61,shares)
        self.assertEqual(w.history(61,rows),initial)
        visible=w.history(62,rows)
        v=visible[-50:]
        self.assertTrue(all(r['day']==61 for r in v))
        self.assertLess(sum(r['revenue'] for r in v),sum(r['revenue'] for r in rows))
        self.assertEqual(w.history(69,rows)[-50:],rows)

    def test_delivery_threshold_normalization_and_pairing(self):
        w=World(self.config,self.cs,12)
        shares={w.ids[0]:.0004,w.ids[1]:.9996}
        rows,e=w.step(61,shares)
        self.assertEqual(rows[0]['budget'],0)
        self.assertEqual(rows[0]['spend'],0)
        self.assertAlmostEqual(sum(r['budget'] for r in rows),1999.2)
        self.assertEqual((rows,e),w.step(61,{c:v*5 for c,v in shares.items()}))
        self.assertEqual((rows,e),World(self.config,self.cs,12).step(61,shares))
        other=World(self.config,self.cs,13).step(61,shares)
        self.assertNotEqual((rows,e),other)

    def test_oracle_matches_exhaustive_integer_optimum(self):
        w=World.__new__(World)
        w.ids=['A','B','C'];w.config={'daily_budget':10}
        for rates in itertools.permutations([1,2,3]):
            params=dict(zip(w.ids,zip(rates,[3,4,8])))
            w.parameters=lambda day:params
            a=w.clairvoyant(61)
            got=sum(min(10*a[c],params[c][1])*params[c][0] for c in w.ids)
            best=max(sum(min(b,params[c][1])*params[c][0] for c,b in zip(w.ids,alloc))
                     for alloc in itertools.product(range(11),repeat=3) if sum(alloc)==10)
            self.assertAlmostEqual(got,best)

    def test_expected_oracle_dominates_and_flat_has_no_headroom(self):
        for scenario in ('base','long_lag','outage','no_capacity_no_fatigue','skill_reversal','flat'):
            w=World(self.config,self.cs,3,scenario)
            for day in (61,75,90):
                _,oracle=w.step(day,w.clairvoyant(day))
                for policy in (Uniform,WindowedGreedy,Policy):
                    shares=policy(self.cs,2000,3).allocate(day,w.history(day,[]))
                    _,expected=w.step(day,shares)
                    self.assertGreaterEqual(oracle+1e-8,expected)
                    if scenario=='flat':
                        self.assertAlmostEqual(oracle,expected)

    def test_oracle_dollar_threshold_through_delivery(self):
        w=World(self.config,self.cs,3)
        params={c:((100,1) if i<25 else (1,100)) for i,c in enumerate(w.ids)}
        w.parameters=lambda day:params
        rows,expected=w.step(61,w.clairvoyant(61))
        self.assertTrue(all(r['spend']==1 for r in rows[:25]))
        self.assertAlmostEqual(expected,25*100+1975)

    def test_poisson_mean_and_namespaced_noise(self):
        draws=[poisson(4,rng(i,'unit')) for i in range(5000)]
        self.assertLess(abs(sum(draws)/len(draws)-4),.12)
        self.assertEqual(rng(1,'a').random(),rng(1,'a').random())
        self.assertNotEqual(rng(1,'a').random(),rng(1,'b').random())
        high=[poisson(800,rng(i,'high_lambda')) for i in range(2000)]
        self.assertLess(abs(sum(high)/len(high)-800),3)
        self.assertEqual(poisson(800,rng(1,'high')),poisson(800,rng(1,'high')))

    def test_zero_expected_headroom_is_not_a_ratio(self):
        records=[{n:{'revenue':v,'expected_revenue':100,'spend':100} for n,v in
                  [('B1',100),('B2',101),('Ours',102),('Clairvoyant',103)]}]*3
        s=summarize(records,['B1','B2','Ours','Clairvoyant'])
        self.assertIsNone(s['headroom_fraction'])
        self.assertIsNone(s['expected_reward_headroom_fraction'])

    def test_complete_run_and_interval_repeatability(self):
        a=run(self.config,self.cs,4,'base','Ours')
        self.assertEqual(a,run(self.config,self.cs,4,'base','Ours'))
        self.assertGreater(a['revenue'],0)
        self.assertLessEqual(a['spend'],60000+1e-7)
        self.assertEqual(interval([1,2,3]),interval([1,2,3]))
        self.assertEqual(interval([5]*10),[5,5])


class IsolationTests(unittest.TestCase):
    def test_policy_runs_when_only_policy_file_exists(self):
        data={'cs':load_data('creatives'),'history':load_data('daily_reported')}
        code='''import json,sys,builtins,socket
from policy import Policy
data=json.load(sys.stdin)
def forbidden(*a,**k): raise AssertionError('runtime IO forbidden')
builtins.open=forbidden
socket.socket=forbidden
p=Policy(data['cs'],2000,7)
print(json.dumps(p.allocate(61,data['history']),sort_keys=True))
'''
        with tempfile.TemporaryDirectory() as d:
            shutil.copyfile('policy.py',Path(d)/'policy.py')
            result=subprocess.run([sys.executable,'-c',code],cwd=d,input=json.dumps(data),
                                  text=True,capture_output=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertAlmostEqual(sum(json.loads(result.stdout).values()),1)


if __name__=='__main__':
    unittest.main()
