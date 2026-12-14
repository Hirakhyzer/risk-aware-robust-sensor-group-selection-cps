#!/usr/bin/env python3
"""Run cross-domain robust group selection and export reproducible evidence."""
import argparse
import json
from pathlib import Path
from robust_sensing.benchmarks import DOMAINS, benchmark, greedy_trap
from robust_sensing.evaluation import run_study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=(*DOMAINS, "all"), default="all")
    p.add_argument("--budgets", type=float, nargs="+", default=[1.8, 3.0, 4.5])
    p.add_argument("--alpha", type=float, default=.9)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--verify-exhaustive", action="store_true")
    p.add_argument("--output", type=Path, default=Path("artifacts/study.json"))
    args = p.parse_args()
    studies = []
    for domain in DOMAINS if args.domain == "all" else (args.domain,):
        for budget in args.budgets:
            report = run_study(benchmark(domain, budget, args.horizon),
                               alpha=args.alpha, samples=args.samples, seed=args.seed,
                               verify_exhaustive=args.verify_exhaustive)
            studies.append({"domain": domain, **report})
            exact = report["solutions"]["exact_cvar"]
            greedy = report["solutions"]["greedy_cvar"]
            local = report["solutions"]["local_search_cvar"]
            print(f"{domain} budget={budget:.2f} exact_CVaR={exact['objective_value']:.6f} "
                  f"greedy_gap={greedy['relative_objective_gap']:.6f} "
                  f"local_gap={local['relative_objective_gap']:.6f}")
    diagnostic = run_study(greedy_trap(), alpha=args.alpha, samples=args.samples,
                           seed=args.seed, verify_exhaustive=True)
    trap = diagnostic["solutions"]
    print(f"greedy_trap exact_CVaR={trap['exact_cvar']['objective_value']:.6f} "
          f"greedy_gap={trap['greedy_cvar']['relative_objective_gap']:.6f} "
          f"local_gap={trap['local_search_cvar']['relative_objective_gap']:.6f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"studies":studies, "greedy_trap": diagnostic}, indent=2, allow_nan=False)+"\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
