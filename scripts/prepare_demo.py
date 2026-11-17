"""Generate a self-contained fictional demo and its offline simulator config."""
import csv
import hashlib
import json
import math
import random
from pathlib import Path

from calibrate import calibrate

FORMATS = ("image", "carousel", "short_video", "long_video", "story")
HOOKS = ("feature", "question", "tutorial", "comparison")
REPORTING_FRACTIONS = (.43, .61, .77, .85, .93, .96, .99, 1.0)


def write_csv(name, rows):
    with (Path("data") / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def generate_demo():
    rng = random.Random(92417)
    creatives = [
        {
            "creative_id": f"CR{i + 1:03d}",
            "format": FORMATS[i % len(FORMATS)],
            "hook_type": HOOKS[i % len(HOOKS)],
            "headline": f"Fictional creative {i + 1}",
            "primary_text": ("A sample creative for a fictional catalog. " * (1 + i % 5)).strip(),
            "cta": "Learn more",
            "launch_day": 1 + (11 * i) % 36 if i < 40 else "",
        }
        for i in range(50)
    ]
    served = creatives[:40]
    caps = [65 + rng.randint(0, 150) for _ in served]
    base_returns = [rng.uniform(.65, 2.4) for _ in served]
    final, reported = [], []
    for day in range(1, 61):
        active = [i for i, creative in enumerate(served) if creative["launch_day"] <= day]
        weights = {i: rng.uniform(.5, 2.0) for i in active}
        weight_sum = sum(weights.values())
        for i in active:
            budget = round(2000 * weights[i] / weight_sum, 2)
            spend = min(budget, caps[i])
            age = day - served[i]["launch_day"]
            impressions = round(70 * spend)
            clicks = round(impressions * rng.uniform(.01, .03))
            revenue = round(spend * base_returns[i] * math.exp(-.013 * age) * rng.uniform(.78, 1.22), 2)
            purchases = max(1, round(revenue / 45))
            row = {
                "day": day, "creative_id": served[i]["creative_id"], "budget": budget,
                "spend": spend, "impressions": impressions, "clicks": clicks,
                "purchases": purchases, "revenue": revenue,
            }
            final.append(row)
            fraction = REPORTING_FRACTIONS[min(60 - day, len(REPORTING_FRACTIONS) - 1)]
            reported.append(dict(row, purchases=round(purchases * fraction),
                                 revenue=round(revenue * fraction, 2)))
    events = [
        {
            "day": day, "competitor": f"Fictional advertiser {i + 1}", "platform": "meta",
            "format": FORMATS[i % len(FORMATS)], "hook_type": HOOKS[i % len(HOOKS)],
            "primary_text": "Fictional campaign launch.",
        }
        for i, day in enumerate(range(20, 54, 4))
    ]
    Path("data").mkdir(exist_ok=True)
    for name, rows in (("creatives", creatives), ("daily_final", final),
                       ("daily_reported", reported), ("competitor_launches", events)):
        write_csv(name, rows)


def main():
    generate_demo()
    write_json("sim_config.json", calibrate())
    action = json.loads(Path("examples/action_stress_defaults.json").read_text())
    action["base_config_sha256"] = hashlib.sha256(Path("sim_config.json").read_bytes()).hexdigest()
    write_json("action_stress_config.json", action)
    Path("evidence").mkdir(exist_ok=True)
    files = ("policy.py", "baselines.py", "simulation.py", "sim_config.json",
             "evaluate.py", "scripts/calibrate.py")
    write_json("evidence/freeze.json", {
        "sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files},
    })
    print("Prepared fictional inputs and simulator configuration.")


if __name__ == "__main__":
    main()
