"""Run exact VMAT deterministic verification (13/13 checks) and feasibility audit up to T=10^12."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments/tier1"))

import exp_tier1_theory as t1  # noqa: E402


def main():
    audit = t1.exact_audit()
    checks = audit["checks"]
    passed = sum(bool(v) for v in checks.values())
    total = len(checks)
    feas = audit["feasibility"]
    eligible = sum(1 for row in feas if row["eligible_dyadics"])
    print(f"VMAT deterministic checks: {passed}/{total} passed")
    assert passed == total == 13, f"Expected 13/13 checks, got {passed}/{total}"
    print(f"VMAT feasibility audit: {eligible}/{len(feas)} eligible configurations up to T=10^12")
    assert eligible == 0 and len(feas) == 10
    for row in feas:
        print(
            f"  (A={row['A']:3d}, M={row['M']}, L={row['L']:3d}, T={row['T']:>13,d}): "
            f"B={row['B']:12.2f}, min_b_4eps<=1={row['radius_min_dyadic']:.3e}, "
            f"eligible={len(row['eligible_dyadics'])}"
        )
    ref = json.loads((REPO / "results/tier1/results_t1_vmat_audit.json").read_text())
    assert ref["checks"] == checks
    print("PASS: Exact VMAT audit matches archived results/tier1/results_t1_vmat_audit.json.")


if __name__ == "__main__":
    main()
