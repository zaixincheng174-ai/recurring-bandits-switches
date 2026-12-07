"""Reproduce all paper tables (Tables 2-6) and online-appendix CSV tables from archived results."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def load_json(results_dir: Path, rel: str):
    return json.loads((results_dir / rel).read_text())


def exact_bootstrap_ci95(diffs: np.ndarray) -> tuple[float, float]:
    n = len(diffs)
    means = np.array([sum(comb) / n for comb in itertools.product(diffs.tolist(), repeat=n)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def table2_compromise(results_dir: Path) -> str:
    d = load_json(results_dir, "tier1/results_t1_compromise.json")
    order = [
        ("ESMS-Imm", "Immediate admission"),
        ("VMAT-Lite", "VMAT-Lite"),
        ("Two-rate-mTS", "Two-Rate mTS"),
        ("Tuned-single-mTS", "Tuned-Single mTS"),
        ("GLR-klUCB", "GLR-klUCB"),
        ("All-FS", "All-Arm Fixed-Share"),
        ("Known-2-FS", "Known-2 Fixed-Share*"),
    ]
    lines = [
        "### Table 2: Tier 1 Finite-Switch Compromise Stress Test (T=200,000, L=400, 5 seeds)",
        "| Policy | A=16 Total | A=16 Post-window | A=64 Total | A=64 Post-window |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in order:
        s16 = d["summary"]["B/16/exact-L"][key]
        s64 = d["summary"]["B/64/exact-L"][key]
        lines.append(
            f"| {label} | {s16['regret']:,.1f} | {s16['post_window']:,.1f} | "
            f"{s64['regret']:,.1f} | {s64['post_window']:,.1f} |"
        )
    return "\n".join(lines)


def table3_and_4_tier2_headline(results_dir: Path) -> str:
    ml = load_json(results_dir, "tier2/results_t2_movielens.json")
    kr = load_json(results_dir, "tier2/results_t2_kuairec.json")
    st = load_json(results_dir, "tier2/results_t2_stationary_ts.json")
    tags = [
        ("MovieLens closed", ml, "movielens/5/100/200/closed"),
        ("MovieLens open", ml, "movielens/5/100/200/open"),
        ("KuaiRec closed", kr, "kuairec/5/100/200/closed"),
        ("KuaiRec open", kr, "kuairec/5/100/200/open"),
    ]
    methods = [
        ("Two-rate-mTS", "Two-Rate mTS"),
        ("Tuned-single-mTS", "Tuned-Single mTS"),
        ("Stationary-TS", "Stationary TS"),
        ("GLR-klUCB", "GLR-klUCB"),
        ("SW-UCB", "SW-UCB"),
        ("MASTER-UCB", "MASTER-UCB"),
        ("Known-prototype-mTS", "Known-Prototype mTS*"),
        ("Dedup-opt-FS", "Dedup-opt Fixed-Share*"),
        ("Known-M-FS", "Known-M Fixed-Share*"),
    ]
    lines = [
        "### Table 3: Tier 2 Headline Regret (A=100, L=200, M=5, T=100,000, 10 seeds)",
        "| Policy | MovieLens Closed | MovieLens Open | KuaiRec Closed | KuaiRec Open |",
        "|---|---:|---:|---:|---:|",
    ]
    for mkey, label in methods:
        vals = []
        for _, src, tag in tags:
            if mkey == "Stationary-TS":
                v = st["cases"][tag]["stationary"]["regret"]["mean"]
            else:
                v = src["cases"][tag]["summary"][mkey]["regret"]["mean"]
            vals.append(f"{v:,.1f}")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "### Table 4: Tier 2 Headline Paired Differences (Two-Rate mTS minus comparator, 95% bootstrap CI)",
        "| Setting | minus Tuned-Single mTS | 95% CI | minus Stationary TS | 95% CI |",
        "|---|---:|---|---:|---|",
    ]
    for name, src, tag in tags:
        c_sing = src["cases"][tag]["contrasts"]["Tuned-single-mTS"]["regret"]
        c_stat = st["cases"][tag]["contrasts"]["two_rate_minus_stationary"]["regret"]
        lines.append(
            f"| {name} | {c_sing['mean']:+,.1f} | [{c_sing['ci95'][0]:+,.1f}, {c_sing['ci95'][1]:+,.1f}] | "
            f"{c_stat['mean']:+,.1f} | [{c_stat['ci95'][0]:+,.1f}, {c_stat['ci95'][1]:+,.1f}] |"
        )
    return "\n".join(lines)


def table5_movielens_sweep(results_dir: Path) -> str:
    ml = load_json(results_dir, "tier2/results_t2_movielens.json")
    st = load_json(results_dir, "tier2/results_t2_stationary_ts.json")
    mu_full = np.array(ml["table"]["tables"]["5"]["means"])
    lines = [
        "### Table 5: MovieLens Action-Count Sweep (M=5, L=200, 10 seeds)",
        "| Setting | Two-Rate mTS | Stationary TS | Difference | 95% CI | Hindsight Constant |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for a in (10, 25, 50):
        mu = mu_full[:, :a]
        for world in ("closed", "open"):
            tag = f"movielens/5/{a}/200/{world}"
            c = st["cases"][tag]
            tr = c["two_rate"]["regret"]["mean"]
            sr = c["stationary"]["regret"]["mean"]
            diff = c["contrasts"]["two_rate_minus_stationary"]["regret"]
            # Hindsight constant arm mean regret across the 10 streams
            const_vals = []
            for seed in st["test_seeds"]:
                segs = ml["streams"][f"5/200/{world}/{seed}"]
                counts = np.zeros(5, dtype=float)
                for reg, dur in zip(segs["regimes"], segs["durations"]):
                    counts[reg] += dur
                best_opt = np.sum(counts * mu.max(axis=1))
                best_const = np.max(counts @ mu)
                const_vals.append(best_opt - best_const)
            lines.append(
                f"| A={a}, {world} | {tr:,.1f} | {sr:,.1f} | {diff['mean']:+,.1f} | "
                f"[{diff['ci95'][0]:+,.1f}, {diff['ci95'][1]:+,.1f}] | {np.mean(const_vals):,.1f} |"
            )
    return "\n".join(lines)


def table6_tier3b(results_dir: Path) -> str:
    v3b = load_json(results_dir, "tier3b/verified_statistics.json")
    tags = ["cifar_resnet50/closed", "cifar_resnet50/open", "cifar_vit_b16/closed", "cifar_vit_b16/open"]
    order = [
        ("SW-LinUCB", "SW-LinUCB"),
        ("GLR-LinUCB", "CUSUM-LinUCB"),
        ("MASTER-LinUCB", "MASTER-LinUCB"),
        ("DyClu", "Residual-Pool LinUCB"),
        ("Online-LinTS", "Online LinTS"),
        ("Tuned-Single-LinTS", "Tuned-Single LinTS"),
        ("Two-Rate-LinTS", "Two-Rate LinTS"),
        ("Two-Rate-NeuralTS", "Two-Rate NeuralTS"),
        ("Known-Library-Oracle-LinTS", "Known-Library Oracle*"),
    ]
    lines = [
        "### Table 6: Tier 3B CIFAR-100 Cyclic Label Shifts (T=100,000, L=100, M=5, A=20, d=33, floor=132, 5 seeds)",
        "| Policy | ResNet-50 Closed (Reg / Acc%) | ResNet-50 Open (Reg / Acc%) | ViT-B/16 Closed (Reg / Acc%) | ViT-B/16 Open (Reg / Acc%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in order:
        cells = []
        for t in tags:
            m = v3b["means"][t][key]
            cells.append(f"{m['regret']['mean']:,.1f} / {100.0 * m['late_accuracy']['mean']:.2f}%")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def export_online_appendix_csvs(results_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    # 1. Per-seed Tier 3B differences (Two-Rate LinTS minus Tuned-Single LinTS)
    v3b = load_json(results_dir, "tier3b/verified_statistics.json")
    p_seeds = out_dir / "tier3b_per_seed_diffs.csv"
    setting_labels = {
        "cifar_resnet50/closed": "ResNet-50 closed",
        "cifar_resnet50/open": "ResNet-50 open",
        "cifar_vit_b16/closed": "ViT-B/16 closed",
        "cifar_vit_b16/open": "ViT-B/16 open",
    }
    with p_seeds.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "setting", "seed_4501", "seed_4502", "seed_4503", "seed_4504", "seed_4505",
            "mean", "exact_bootstrap_ci95_low", "exact_bootstrap_ci95_high",
            "paired_t4_ci95_low", "paired_t4_ci95_high",
        ])
        for tag, label in setting_labels.items():
            rec = v3b["two_rate_minus_tuned_single_precision"][tag]
            diffs = np.asarray(rec["differences"], dtype=float)
            eb_lo, eb_hi = exact_bootstrap_ci95(diffs)
            t_lo, t_hi = rec["paired_t_ci95"]
            w.writerow([
                label,
                *(f"{x:.2f}" for x in diffs),
                f"{rec['mean']:.2f}",
                f"{eb_lo:.2f}",
                f"{eb_hi:.2f}",
                f"{t_lo:.2f}",
                f"{t_hi:.2f}",
            ])
    written.append(p_seeds)

    # 2. Eight synthetic DEC libraries (Tier 1D)
    t1d = load_json(results_dir, "tier1/results_t1_dec_offset.json")
    formulas = {
        "common_optimum": ("Common optimum", "0.35 + 0.09*sin(0.7*a + r) + 0.40*1{a=0}"),
        "two_optima": ("Two optima", "0.45 + 0.14*1{a=floor(r/2)} + 0.026*cos(a + r)"),
        "strong_disjoint": ("Strong disjoint", "0.38 + 0.40*1{a=r}"),
        "weak_disjoint": ("Weak disjoint", "0.50 + 0.055*1{a=r}"),
        "overlapping_peaks": ("Overlapping peaks", "0.36 + 0.26*exp(-((a - 2*r - 3)/3)^2)"),
        "compromise": ("Compromise", "0.32 + 0.32*1{a=r} + 0.27*1{a=6}"),
        "informative_sensors": ("Informative sensors", "0.38 + 0.19*1{a=r} + c_{r,a} (c=0 for a<8; +0.15 if a+r=0 mod 4 else -0.19)"),
        "asymmetric": ("Asymmetric", "0.33 + 0.055*sin(0.7*a + 0.9*r) + (0.12 + 0.055*r)*1{a=r+2}"),
    }
    p_dec = out_dir / "dec_libraries.csv"
    with p_dec.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["library_key", "library_name", "mean_formula", "d0_hat", "dec_diagnostic", "known_prototype_mts_mean_regret"])
        for key, (name, expr) in formulas.items():
            rec = t1d["dec"][key]
            w.writerow([
                key,
                name,
                expr,
                f"{rec['d0_estimate']:.6f}",
                f"{rec['complexity']:.2f}",
                f"{rec['mean_regret']:.2f}",
            ])
    written.append(p_dec)
    return written


def main():
    ap = argparse.ArgumentParser(description="Reproduce all paper tables and online-appendix CSVs.")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    ap.add_argument("--export-online-csvs", type=Path, default=REPO / "results/online_appendix")
    ap.add_argument("--write-markdown", type=Path, default=None)
    args = ap.parse_args()

    sections = [
        table2_compromise(args.results_dir),
        table3_and_4_tier2_headline(args.results_dir),
        table5_movielens_sweep(args.results_dir),
        table6_tier3b(args.results_dir),
    ]
    report = "\n\n".join(sections) + "\n"
    print(report)
    if args.write_markdown is not None:
        args.write_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.write_markdown.write_text(report)
    written = export_online_appendix_csvs(args.results_dir, args.export_online_csvs)
    print("Exported online-appendix CSVs:", [str(p) for p in written])


if __name__ == "__main__":
    main()
