# Creative Rotation Brain

An offline Python project for allocating a daily budget across 50 creatives. The policy handles revisable observations, reserves small trials for new creatives, limits concentration, and explains each allocation. It uses only the inputs supplied to `Policy` and has no runtime files or network dependencies.

The simulator compares the policy with equal allocation and a rolling greedy baseline. A separate stress experiment models how spend can wear out a creative. The buyer review tool previews exact-dollar locks and exclusions while enforcing the budget and concentration cap. It never connects to an ad platform.

Python 3.11 or later is required. From the repository root:

```sh
python3 scripts/prepare_demo.py
python3 -m unittest discover -s tests -v
python3 buyer_review.py --request examples/buyer_request.json
```

The preparation command generates fresh fictional inputs and replaces the local, ignored demo data and configuration. To run the offline evaluations on those inputs:

```sh
python3 evaluate.py --suite headline --output evidence/demo-headline.json
python3 action_stress.py --output evidence/demo-fatigue.json
python3 benchmark.py
```

The numbers from these commands describe the generated demo world. The stress comparator that knows current creative performance optimizes one day at a time. It does not establish the best possible result over the full horizon.

This standalone copy preserves the implementation milestones in separate commits. It uses a newly written fixture generator and includes no original assessment materials, data, recordings, credentials, or submitted archive. Implementation and review were done with Codex.
