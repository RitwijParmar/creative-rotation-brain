import copy
import json
import random
import subprocess
import sys
import unittest
from decimal import Decimal

from buyer_review import InfeasibleOverride, review_allocation


class BuyerReviewTests(unittest.TestCase):
    ids=[f'C{i:02}' for i in range(50)]

    def cents(self,result):
        return {c:int(Decimal(r['final_dollars'])*100) for c,r in result['allocations'].items()}

    def check(self,result,locks=None,excluded=()):
        amounts=self.cents(result)
        self.assertEqual(set(amounts),set(self.ids))
        self.assertEqual(sum(amounts.values()),200000)
        self.assertTrue(all(0<=v<=24000 for v in amounts.values()))
        self.assertAlmostEqual(sum(result['shares'].values()),1)
        self.assertEqual(sum(int(Decimal(r['proposed_dollars'])*100) for r in result['allocations'].values()),200000)
        self.assertEqual(sum(int(Decimal(r['change_dollars'])*100) for r in result['allocations'].values()),0)
        for c,v in (locks or {}).items():self.assertEqual(amounts[c],int(Decimal(str(v))*100))
        for c in excluded:self.assertEqual(amounts[c],0)

    def test_uniform_and_feasible_proposal_unchanged(self):
        result=review_allocation(self.ids,dict.fromkeys(self.ids,.02))
        self.check(result)
        self.assertEqual(set(self.cents(result).values()),{4000})
        self.assertEqual({r['reason'] for r in result['allocations'].values()},{'unchanged'})

    def test_locks_exclusions_retry_order_and_inputs(self):
        weights={c:i+1 for i,c in enumerate(self.ids)}
        locks={'C00':'123.45','C01':'0.00'}
        excluded=['C02','C03']
        original=copy.deepcopy((weights,locks,excluded))
        result=review_allocation(self.ids,weights,locks,excluded)
        self.check(result,locks,excluded)
        self.assertEqual(result,review_allocation(self.ids,weights,locks,excluded))
        self.assertEqual(result,review_allocation(list(reversed(self.ids)),dict(reversed(list(weights.items()))),
                                                dict(reversed(list(locks.items()))),list(reversed(excluded))))
        self.assertEqual((weights,locks,excluded),original)

    def test_caps_zero_remainder_weights_and_fractional_cents(self):
        result=review_allocation(self.ids,{'C00':1})
        self.check(result)
        self.assertEqual(self.cents(result)['C00'],24000)
        result=review_allocation(self.ids,{}, {'C00':'0.01'})
        self.check(result,{'C00':'.01'})
        self.assertEqual(result['delivery_warnings'],['C00'])
        self.assertEqual(self.cents(result)['C01'],4082)  # tie breaks by ID
        self.assertEqual(self.cents(result)['C49'],4081)

    def test_infeasible_constraints(self):
        cases=[({'C00':250},[]),({'C00':1},['C00']),
               ({},self.ids[8:]),(dict.fromkeys(self.ids,50),[]),
               ({'C00':0},self.ids[1:])]
        for locks,excluded in cases:
            with self.assertRaises(InfeasibleOverride):
                review_allocation(self.ids,{},locks,excluded)

    def test_invalid_inputs_and_compatible_zero_exclusion(self):
        for proposal in ({'ALIEN':1},{'C00':float('nan')},{'C00':float('inf')},
                         {'C00':-1},{'C00':True}):
            with self.assertRaises(ValueError):review_allocation(self.ids,proposal)
        for lock in ('1.001',float('nan'),-1,True):
            with self.assertRaises(ValueError):review_allocation(self.ids,{}, {'C00':lock})
        with self.assertRaises(ValueError):review_allocation(self.ids+self.ids, {})
        with self.assertRaises(ValueError):review_allocation(self.ids,{},[])
        result=review_allocation(self.ids,{}, {'C00':0}, ['C00'])
        self.check(result,{'C00':0},['C00'])

    def test_all_locked_and_randomized_conservation(self):
        all_locked=dict.fromkeys(self.ids,40)
        self.check(review_allocation(self.ids,{},all_locked),all_locked)
        generator=random.Random(37)
        for _ in range(40):
            weights={c:generator.choice([0,generator.random()*100]) for c in self.ids}
            locks={c:generator.randint(0,24000)/100 for c in self.ids[:3]}
            excluded=self.ids[3:generator.randint(3,15)]
            self.check(review_allocation(self.ids,weights,locks,excluded),locks,excluded)

    def test_cli_rejects_without_emitting_allocation(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            request=Path(d)/'request.json'
            request.write_text(json.dumps({'proposed_shares':{},'locks_dollars':{'CR001':250}}))
            result=subprocess.run([sys.executable,'buyer_review.py','--request',str(request)],
                                  capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,2)
        self.assertEqual(json.loads(result.stdout)['status'],'infeasible')
        self.assertNotIn('shares',json.loads(result.stdout))

    def test_cli_does_not_round_noncent_numeric_lock_through_float(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            request=Path(d)/'request.json'
            request.write_text('{"proposed_shares":{},"locks_dollars":{"CR001":1.00000000000000001}}')
            result=subprocess.run([sys.executable,'buyer_review.py','--request',str(request)],
                                  capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,2)
        self.assertEqual(json.loads(result.stdout)['status'],'invalid_input')
        self.assertIn('cent precision',json.loads(result.stdout)['error'])


if __name__=='__main__':
    unittest.main()
