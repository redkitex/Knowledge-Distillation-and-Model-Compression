#!/usr/bin/env python3
"""Regenerate all B3 figures and the size/speed/accuracy table strictly from results/."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from kd.stats import (
    agreement,
    align,
    final_answer,
    n_tokens,
    paired_bootstrap_diff_ci,
    parse_run_id,
    wilson_ci,
)

ARMS_ORDER = ["human", "teacher", "onpolicy", "ref_hardlabel"]
ALL_GROUPS_ORDER = ["ref_teacher", "ref_student0"] + ARMS_ORDER
MAIN_SEEDS = (1, 2, 3)

ARM_LABELS = {
    "ref_teacher": "Teacher (4B)",
    "ref_student0": "Untrained (0.6B)",
    "human": "Human (KD)",
    "teacher": "Teacher (KD)",
    "onpolicy": "On-Policy (KD)",
    "ref_hardlabel": "Hard Labels (CE)",
    "onpolicy_rkl": "On-Policy (Rev KL)",
}
ARM_COLORS = {
    "ref_teacher": "#d62728",
    "ref_student0": "#4d4d4d",
    "human": "#1f77b4",
    "teacher": "#ff7f0e",
    "onpolicy": "#2ca02c",
    "ref_hardlabel": "#8c564b",
    "onpolicy_rkl": "#9467bd",
}
SEED_MARKERS = {1: "^", 2: "o", 3: "s"}
SEED_COLORS = {1: "#1b365d", 2: "#008080", 3: "#2b6cb0"}

MODEL_PARAMS_B = {
    "ref_teacher": 4.0,
    "ref_student0": 0.6,
    "human": 0.6,
    "teacher": 0.6,
    "onpolicy": 0.6,
    "ref_hardlabel": 0.6,
}


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_run_log(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    runs: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            run_id = (row.get("run_id") or row.get("run") or "").strip()
            if run_id:
                runs[run_id] = row
    return runs


def is_main_or_ref(run_id: str) -> bool:
    if run_id in ("ref_teacher", "ref_student0"):
        return True
    if run_id.startswith("pilot_"):
        return False
    arm, seed = parse_run_id(run_id)
    return arm in ARMS_ORDER and seed in MAIN_SEEDS


def compute_step_time(train_log: List[Dict[str, Any]], run_info: Dict[str, Any]) -> float:
    """Compute mean seconds per optimizer step from run_info or train_log."""
    summary = run_info.get("summary") or {}
    train_s = summary.get("train_seconds")
    steps = summary.get("steps")
    if train_s and steps:
        return float(train_s) / float(steps)

    step_times = [
        float(r["step_time_s"])
        for r in train_log
        if "step_time_s" in r and r["step_time_s"] is not None
    ]
    if step_times:
        return float(np.mean(step_times))

    elapsed = [
        float(r["elapsed_s"])
        for r in train_log
        if "elapsed_s" in r and r["elapsed_s"] is not None
    ]
    if not elapsed:
        return 0.0
    if len(elapsed) > 1 and all(elapsed[i] <= elapsed[i + 1] for i in range(len(elapsed) - 1)):
        step_nums = [int(r.get("step", i + 1)) for i, r in enumerate(train_log)]
        total_steps = max(step_nums[-1], len(elapsed), 1)
        return float(elapsed[-1] / total_steps)
    return float(np.mean(elapsed))


def collect_runs(results_dir: Path, max_new_tokens: int = 512) -> Dict[str, Dict[str, Any]]:
    """Collect main training runs (seeds 1-3) and references from results/."""
    run_log = read_run_log(results_dir / "run_log.csv")
    runs_dir = results_dir / "runs"
    all_run_ids = set(run_log.keys())
    if runs_dir.exists():
        for p in runs_dir.iterdir():
            if p.is_dir() and not p.name.startswith("."):
                all_run_ids.add(p.name)

    data: Dict[str, Dict[str, Any]] = {}
    for run_id in sorted(all_run_ids):
        if not is_main_or_ref(run_id):
            continue
        arm, seed = parse_run_id(run_id)
        run_folder = runs_dir / run_id
        preds = read_jsonl(run_folder / "predictions.jsonl")
        train_log = read_jsonl(run_folder / "train_log.jsonl")
        eval_summary = read_json(run_folder / "eval_summary.json")
        run_info = read_json(run_folder / "run_info.json")
        log_row = run_log.get(run_id, {})

        lengths: List[int] = []
        truncated_flags: List[int] = []
        correct_flags: List[int] = []

        for p in preds:
            is_corr = int(bool(p.get("correct", p.get("is_correct", False))))
            correct_flags.append(is_corr)

            tok_len = n_tokens(p)
            if tok_len is not None:
                lengths.append(int(tok_len))

            is_trunc = p.get("truncated")
            if is_trunc is None and tok_len is not None:
                is_trunc = int(tok_len) >= max_new_tokens
            truncated_flags.append(int(bool(is_trunc)))

        n_eval = len(correct_flags)
        k_corr = sum(correct_flags)
        if n_eval > 0:
            acc = k_corr / n_eval
            ci_low, ci_high = wilson_ci(k_corr, n_eval)
        elif "accuracy" in eval_summary and eval_summary["accuracy"] is not None:
            acc = float(eval_summary["accuracy"])
            n_eval = int(eval_summary.get("n") or eval_summary.get("n_examples") or 1319)
            k_corr = int(round(acc * n_eval))
            ci_low, ci_high = wilson_ci(k_corr, n_eval)
        else:
            continue

        eval_sec = float(eval_summary.get("elapsed_seconds") or 0.0)
        gpu_hours = float(run_info.get("gpu_hours") or log_row.get("gpu_hours") or 0.0)
        step_sec = compute_step_time(train_log, run_info)
        train_tokens = int((run_info.get("summary") or {}).get("tokens") or 0)

        data[run_id] = {
            "run_id": run_id,
            "arm": arm,
            "seed": seed,
            "n": n_eval,
            "k": k_corr,
            "accuracy": acc,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "predictions": preds,
            "mean_length": float(np.mean(lengths)) if lengths else 0.0,
            "median_length": float(np.median(lengths)) if lengths else 0.0,
            "truncation_rate": float(np.mean(truncated_flags)) if truncated_flags else 0.0,
            "train_log": train_log,
            "train_tokens": train_tokens,
            "eval_time_s": eval_sec,
            "step_time_s": step_sec,
            "gpu_hours": gpu_hours,
        }

    teacher_preds = data.get("ref_teacher", {}).get("predictions", [])
    for run_id, info in data.items():
        if teacher_preds and info["predictions"] and run_id != "ref_teacher":
            agr = agreement(info["predictions"], teacher_preds)
            info["teacher_agreement"] = agr["agreement"]
            info["teacher_wrong_agreement"] = agr["agreement_when_teacher_wrong"]
        else:
            info["teacher_agreement"] = None
            info["teacher_wrong_agreement"] = None

    return data


def write_size_speed_table(data: Dict[str, Dict[str, Any]], tables_dir: Path) -> None:
    """Write the B3 size, speed, training cost, and accuracy table (CSV + Markdown)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    teacher_eval_s = data.get("ref_teacher", {}).get("eval_time_s", 0.0)

    comp_rows: List[Dict[str, Any]] = []
    for arm in ALL_GROUPS_ORDER:
        runs = [v for v in data.values() if v["arm"] == arm]
        if not runs:
            continue
        accs = [r["accuracy"] * 100 for r in runs]
        step_secs = [r["step_time_s"] for r in runs if r["step_time_s"] > 0]
        eval_secs = [r["eval_time_s"] for r in runs if r["eval_time_s"] > 0]
        gpu_hrs = [r["gpu_hours"] for r in runs if r["gpu_hours"] > 0 and arm in ARMS_ORDER]
        mean_eval = float(np.mean(eval_secs)) if eval_secs else 0.0
        speedup = f"{teacher_eval_s / mean_eval:.2f}x" if (teacher_eval_s > 0 and mean_eval > 0) else "-"

        if len(accs) > 1:
            acc_str = f"{np.mean(accs):.1f} ({np.min(accs):.1f}-{np.max(accs):.1f})"
        else:
            acc_str = f"{accs[0]:.1f}"

        comp_rows.append(
            {
                "model_or_arm": ARM_LABELS.get(arm, arm),
                "params_b": f"{MODEL_PARAMS_B.get(arm, 0.6):.1f}",
                "compression": "1.0x" if arm == "ref_teacher" else "6.7x",
                "accuracy_pct": acc_str,
                "train_sec_per_step": f"{np.mean(step_secs):.2f}" if step_secs else "-",
                "train_gpu_hours": f"{np.mean(gpu_hrs):.2f}" if gpu_hrs else "-",
                "eval_time_sec": f"{mean_eval:.1f}" if mean_eval > 0 else "-",
                "eval_speedup": speedup,
            }
        )

    if not comp_rows:
        return

    fields = list(comp_rows[0].keys())
    with (tables_dir / "size_speed_accuracy.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comp_rows)

    headers = [
        "Model / Arm",
        "Params (B)",
        "Compression",
        "Accuracy % (range)",
        "Train s/step",
        "Train GPU-h",
        "Eval time (s)",
        "Eval speedup",
    ]
    with (tables_dir / "size_speed_accuracy.md").open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for r in comp_rows:
            f.write("| " + " | ".join(str(r[k]) for k in fields) + " |\n")


def plot_fig1_accuracy(data: Dict[str, Dict[str, Any]], figures_dir: Path) -> None:
    """Figure 1: GSM8K test accuracy per arm (all 3 seeds + 95% Wilson CIs) with references."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    arms_present = [a for a in ARMS_ORDER if any(v["arm"] == a for v in data.values())] or ARMS_ORDER

    seed_legend_done: set[int] = set()
    mean_legend_done = False

    for x_idx, arm in enumerate(arms_present):
        arm_runs = sorted(
            [v for v in data.values() if v["arm"] == arm],
            key=lambda r: (r["seed"] or 0),
        )
        offsets = np.linspace(-0.16, 0.16, max(len(arm_runs), 1)) if len(arm_runs) > 1 else [0.0]
        for r, dx in zip(arm_runs, offsets):
            s = r["seed"] or 1
            acc_pct = r["accuracy"] * 100
            low_pct = r["ci_low"] * 100
            high_pct = r["ci_high"] * 100
            lbl = f"Seed {s}" if s not in seed_legend_done else None
            seed_legend_done.add(s)
            ax.errorbar(
                x_idx + dx,
                acc_pct,
                yerr=[[acc_pct - low_pct], [high_pct - acc_pct]],
                fmt=SEED_MARKERS.get(s, "o"),
                color=SEED_COLORS.get(s, "#333333"),
                capsize=3.5,
                markersize=6.5,
                linewidth=1.3,
                label=lbl,
            )
        if arm_runs:
            mean_acc = float(np.mean([r["accuracy"] * 100 for r in arm_runs]))
            ax.scatter(
                [x_idx],
                [mean_acc],
                marker="D",
                s=65,
                color="white",
                edgecolor="black",
                linewidth=1.4,
                zorder=6,
                label="3-seed mean" if not mean_legend_done else None,
            )
            mean_legend_done = True

    if "ref_teacher" in data:
        t_acc = data["ref_teacher"]["accuracy"] * 100
        ax.axhline(
            t_acc,
            color=ARM_COLORS["ref_teacher"],
            linestyle="--",
            linewidth=1.5,
            label=f"Teacher 4B ({t_acc:.1f}%)",
        )
    if "ref_student0" in data:
        s_acc = data["ref_student0"]["accuracy"] * 100
        ax.axhline(
            s_acc,
            color=ARM_COLORS["ref_student0"],
            linestyle=":",
            linewidth=1.6,
            label=f"Untrained 0.6B ({s_acc:.1f}%)",
        )

    ax.set_xticks(range(len(arms_present)))
    ax.set_xticklabels([ARM_LABELS.get(a, a) for a in arms_present])
    ax.set_ylim(32, 98)
    ax.set_ylabel("GSM8K Test Accuracy (%)")
    ax.set_title("GSM8K Accuracy by Training Text Source (All 3 Seeds, 95% Wilson CIs)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_accuracy_per_arm.pdf")
    fig.savefig(figures_dir / "fig1_accuracy_per_arm.png", dpi=200)
    plt.close(fig)


def plot_fig2_paired_diffs(data: Dict[str, Dict[str, Any]], figures_dir: Path) -> None:
    """Figure 2: Per-seed paired accuracy differences with 95% paired bootstrap CIs."""
    pairs = [
        ("onpolicy", "ref_student0", "On-Policy - Untrained"),
        ("teacher", "ref_student0", "Teacher - Untrained"),
        ("human", "ref_student0", "Human - Untrained"),
        ("ref_hardlabel", "ref_student0", "Hard Labels - Untrained"),
        ("onpolicy", "teacher", "On-Policy - Teacher"),
        ("onpolicy", "human", "On-Policy - Human"),
        ("teacher", "human", "Teacher - Human"),
        ("human", "ref_hardlabel", "Human (KD) - Hard Labels"),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.2)
    ax.axhline(3.5, color="#cccccc", linestyle="-", linewidth=0.9)

    plotted_any = False
    seed_legend_done: set[int] = set()
    seed_offsets = {1: -0.22, 2: 0.0, 3: 0.22}

    for row_idx, (arm_a, arm_b, _) in enumerate(pairs):
        for s in MAIN_SEEDS:
            run_a = data.get(f"{arm_a}_s{s}") if arm_a in ARMS_ORDER else data.get(arm_a)
            run_b = data.get(f"{arm_b}_s{s}") if arm_b in ARMS_ORDER else data.get(arm_b)
            if not run_a or not run_b:
                continue
            preds_a, preds_b = run_a["predictions"], run_b["predictions"]
            if not preds_a or not preds_b:
                continue
            aligned_a, aligned_b = align(preds_a, preds_b, shared_only=False)
            ca = [int(bool(r["correct"])) for r in aligned_a]
            cb = [int(bool(r["correct"])) for r in aligned_b]
            diff, (low, high) = paired_bootstrap_diff_ci(ca, cb)
            diff_pp, low_pp, high_pp = diff * 100, low * 100, high * 100

            lbl = f"Seed {s}" if s not in seed_legend_done else None
            seed_legend_done.add(s)
            ax.errorbar(
                diff_pp,
                row_idx + seed_offsets[s],
                xerr=[[diff_pp - low_pp], [high_pp - diff_pp]],
                fmt=SEED_MARKERS[s],
                color=SEED_COLORS[s],
                capsize=3,
                markersize=5.5,
                linewidth=1.3,
                label=lbl,
            )
            plotted_any = True

    if plotted_any:
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels([p[2] for p in pairs])
        ax.invert_yaxis()
        ax.legend(loc="lower left", frameon=True, fontsize=8.5)
    else:
        ax.text(
            0.5,
            0.5,
            "No paired prediction files found yet in results/runs/",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlabel("Paired Accuracy Difference (percentage points, 95% Bootstrap CI)")
    ax.set_title("Paired Accuracy Comparisons Across All 3 Seeds")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_paired_differences.pdf")
    fig.savefig(figures_dir / "fig2_paired_differences.png", dpi=200)
    plt.close(fig)


def _rolling_mean(values: List[float], window: int = 20) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_fig3_training_loss(data: Dict[str, Dict[str, Any]], figures_dir: Path) -> None:
    """Figure 3: Training loss over 500 steps for all 12 main runs (20-step moving average)."""
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    window = 20
    plotted = False

    for arm in ARMS_ORDER:
        arm_runs = sorted(
            [v for v in data.values() if v["arm"] == arm and v["train_log"]],
            key=lambda r: (r["seed"] or 0),
        )
        if not arm_runs:
            continue
        color = ARM_COLORS.get(arm, "#333333")
        smoothed_curves: List[np.ndarray] = []
        common_steps: Optional[np.ndarray] = None

        for r in arm_runs:
            tlog = r["train_log"]
            steps = np.asarray([int(row.get("step", i + 1)) for i, row in enumerate(tlog)])
            losses = [float(row.get("loss", row.get("train_loss", 0.0))) for row in tlog]
            smooth = _rolling_mean(losses, window=window)
            x_smooth = steps[window - 1 :] if len(steps) >= window else steps
            ax.plot(x_smooth, smooth, color=color, alpha=0.35, linewidth=1.1)
            smoothed_curves.append(smooth)
            if common_steps is None or len(x_smooth) < len(common_steps):
                common_steps = x_smooth
            plotted = True

        if smoothed_curves and common_steps is not None:
            min_len = min(len(c) for c in smoothed_curves)
            mean_curve = np.mean([c[:min_len] for c in smoothed_curves], axis=0)
            ax.plot(
                common_steps[:min_len],
                mean_curve,
                color=color,
                linewidth=2.2,
                label=f"{ARM_LABELS.get(arm, arm)} (mean of {len(arm_runs)} seeds)",
            )

    if not plotted:
        ax.text(
            0.5,
            0.5,
            "No train_log.jsonl files found yet in results/runs/",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlabel("Optimizer Step (20-step moving average; faint lines = individual seeds)")
    ax.set_ylabel("Training Loss (Forward KL or Cross-Entropy)")
    ax.set_title("Training Loss Over 500 Steps Across All Four Arms (3 Seeds Each)")
    ax.grid(True, linestyle="--", alpha=0.4)
    if plotted:
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_training_loss.pdf")
    fig.savefig(figures_dir / "fig3_training_loss.png", dpi=200)
    plt.close(fig)


def plot_fig4_length_truncation(data: Dict[str, Dict[str, Any]], figures_dir: Path) -> None:
    """Figure 4: Mean answer length and 512-token truncation rate per arm (with seed dots)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4))
    arms_present = [
        a for a in ALL_GROUPS_ORDER if any(v["arm"] == a and v["n"] > 0 for v in data.values())
    ]

    if arms_present:
        x = np.arange(len(arms_present))
        mean_lens: List[float] = []
        mean_truncs: List[float] = []
        colors = [ARM_COLORS.get(a, "#555555") for a in arms_present]

        for a in arms_present:
            runs = [r for r in data.values() if r["arm"] == a and r["n"] > 0]
            mean_lens.append(float(np.mean([r["mean_length"] for r in runs])))
            mean_truncs.append(float(np.mean([r["truncation_rate"] * 100 for r in runs])))

        ax1.bar(x, mean_lens, color=colors, alpha=0.78, edgecolor="black", linewidth=0.8)
        ax2.bar(x, mean_truncs, color=colors, alpha=0.78, edgecolor="black", linewidth=0.8)

        # Overlay individual seeds so seed spread is visible
        for idx, a in enumerate(arms_present):
            runs = sorted(
                [r for r in data.values() if r["arm"] == a and r["n"] > 0],
                key=lambda r: (r["seed"] or 0),
            )
            if len(runs) > 1:
                offsets = np.linspace(-0.18, 0.18, len(runs))
                for r, dx in zip(runs, offsets):
                    ax1.scatter(idx + dx, r["mean_length"], color="black", s=22, zorder=5)
                    ax2.scatter(idx + dx, r["truncation_rate"] * 100, color="black", s=22, zorder=5)

        labels = [ARM_LABELS.get(a, a) for a in arms_present]
        for ax in (ax1, ax2):
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.grid(axis="y", linestyle="--", alpha=0.4)

        ax1.set_ylabel("Mean Generated Length (tokens)")
        ax1.set_title("Evaluation Answer Length (dots = seeds)")
        ax2.set_ylabel("Truncated at 512-Token Cap (%)")
        ax2.set_title("Answer Truncation Rate (dots = seeds)")
    else:
        for ax in (ax1, ax2):
            ax.text(
                0.5,
                0.5,
                "No predictions.jsonl files found yet",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_answer_length_truncation.pdf")
    fig.savefig(figures_dir / "fig4_answer_length_truncation.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all B3 figures and tables from results/.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    figures_dir = args.results_dir / "figures"
    tables_dir = args.results_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    data = collect_runs(args.results_dir, max_new_tokens=args.max_new_tokens)
    write_size_speed_table(data, tables_dir)
    plot_fig1_accuracy(data, figures_dir)
    plot_fig2_paired_diffs(data, figures_dir)
    plot_fig3_training_loss(data, figures_dir)
    plot_fig4_length_truncation(data, figures_dir)
    print(f"Generated figures in {figures_dir} and size/speed table in {tables_dir} ({len(data)} runs processed).")


if __name__ == "__main__":
    main()
