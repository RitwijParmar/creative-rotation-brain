"""Local protocol/latency smoke run; synthetic feedback is NOT quality evidence."""
import hashlib
import json
import platform
import time
from pathlib import Path

from policy import Policy
from simulation import load_data


def main():
    cs, history = load_data('creatives'), load_data('daily_reported')
    p, elapsed, snapshot = Policy(cs,2000,7), [], None
    for day in range(61,91):
        start=time.perf_counter()
        shares=p.allocate(day,history)
        elapsed.append(time.perf_counter()-start)
        assert abs(sum(shares.values())-1)<1e-9
        assert min(shares.values())>=.002-1e-10 and max(shares.values())<=.12+1e-10
        if day==61:
            snapshot={c:p.diagnostics[c] for c in sorted(shares,key=lambda c:(-shares[c],c))[:10]}
        # Explicit synthetic final feedback, solely to grow cumulative input size.
        for c,share in shares.items():
            dollars=share*2000
            history.append(dict(day=day,creative_id=c,budget=dollars,spend=dollars,
                                impressions=round(dollars*80),clicks=round(dollars),
                                purchases=round(dollars/30),revenue=dollars*2))
    assert max(elapsed)<10 and sum(elapsed)<600
    out={'purpose':'local latency/protocol smoke; synthetic feedback, no lift claim',
         'python':platform.python_version(), 'policy_sha256':hashlib.sha256(Path('policy.py').read_bytes()).hexdigest(),
         'decisions':30,'max_decision_seconds':max(elapsed),'total_decision_seconds':sum(elapsed),
         'largest_input_rows':len(history)-50,'first_decision_top10':snapshot}
    print(json.dumps(out,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
