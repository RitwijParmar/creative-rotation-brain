import copy
import json
import math
import unittest
from pathlib import Path

from action_stress import ActionWorld, run_policy
from simulation import World, load_data


class ActionStressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=json.loads(Path('sim_config.json').read_text())
        cls.action=json.loads(Path('action_stress_config.json').read_text())
        cls.creatives=load_data('creatives')

    def test_zero_effect_matches_original_world_exactly(self):
        action=dict(self.action,wear_per_1000_delivered=0,initial_wear=0,calendar_fatigue_multiplier=1)
        a=ActionWorld(self.base,self.creatives,13,action)
        b=World(self.base,self.creatives,13)
        shares=dict.fromkeys(a.ids,.02)
        ha,hb=[],[]
        for day in range(61,91):
            self.assertEqual(a.history(day,ha),b.history(day,hb))
            ra,ea=a.step(day,shares);rb,eb=b.step(day,shares)
            self.assertEqual((ra,ea),(rb,eb))
            ha.extend(ra);hb.extend(rb)

    def test_actions_change_future_returns_not_exogenous_noise(self):
        a=ActionWorld(self.base,self.creatives,17,self.action)
        b=ActionWorld(self.base,self.creatives,17,self.action)
        cid,other=a.ids[:2]
        ra,_=a.step(61,{cid:1})
        b.step(61,{other:1})
        self.assertEqual(a.base,b.base)
        self.assertEqual(World.parameters(a,62),World.parameters(b,62))
        self.assertGreater(a.wear[cid],b.wear[cid])
        expected=self.action['wear_per_1000_delivered']*ra[0]['spend']/1000
        self.assertAlmostEqual(a.wear[cid],expected)
        self.assertLess(a.parameters(62)[cid][0],b.parameters(62)[cid][0])
        self.assertEqual(a.parameters(62)[cid][1],b.parameters(62)[cid][1])

    def test_rest_recovers_and_zero_delivery_does_not_add_wear(self):
        w=ActionWorld(self.base,self.creatives,17,self.action)
        cid,other=w.ids[:2]
        w.step(61,{cid:1})
        before=w.wear[cid]
        w.step(62,{other:1})
        self.assertAlmostEqual(w.wear[cid],before*self.action['daily_retention'])
        self.assertLess(w.wear[cid],before)
        w.step(63,{cid:.0004,other:.9996})
        self.assertAlmostEqual(w.wear[cid],before*self.action['daily_retention']**2)

    def test_oracle_scoring_pure_and_steps_sequential(self):
        w=ActionWorld(self.base,self.creatives,17,self.action)
        before=copy.deepcopy((w.wear,w.next_day))
        a=w.myopic(61);b=w.myopic(61)
        self.assertEqual(a,b)
        self.assertEqual((w.wear,w.next_day),before)
        with self.assertRaises(ValueError):w.parameters(62)
        with self.assertRaises(ValueError):w.step(62,a)
        w.step(61,a)
        with self.assertRaises(ValueError):w.step(61,a)

    def test_visibility_and_expected_relaxation_bound(self):
        w=ActionWorld(self.base,self.creatives,17,self.action)
        initial=w.history(61,[])
        rows,_=w.step(61,dict.fromkeys(w.ids,.02))
        self.assertEqual(w.history(61,rows),initial)
        self.assertTrue(all(r['day']<62 for r in w.history(62,rows)))
        relaxed=dict(self.action,**self.action['upper_bound_relaxation'])
        bound=run_policy(self.base,relaxed,self.creatives,17,'TruthMyopic')['expected_revenue']
        for name in ('B1','B2','Ours','TruthMyopic'):
            result=run_policy(self.base,self.action,self.creatives,17,name)
            self.assertLessEqual(result['expected_revenue'],bound+1e-7)
            self.assertLessEqual(result['spend'],60000+1e-7)

    def test_repeated_run_and_invalid_parameters(self):
        a=run_policy(self.base,self.action,self.creatives,19,'Ours')
        self.assertEqual(a,run_policy(self.base,self.action,self.creatives,19,'Ours'))
        for override in ({'daily_retention':1.1},{'wear_per_1000_delivered':-.1},
                         {'initial_wear':float('nan')},{'calendar_fatigue_multiplier':2}):
            with self.assertRaises(ValueError):
                ActionWorld(self.base,self.creatives,17,dict(self.action,**override))


if __name__=='__main__':
    unittest.main()
