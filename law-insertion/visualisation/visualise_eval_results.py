"""
Visualise Law-Insertion Evaluation Results

Produces two bar charts with % labels:
  1. Content Completeness — coverage % per check
  2. Parent-Child Gold Standard — accuracy by relationship group

Usage:
    python visualise_eval_results.py
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

_EVAL_DIR = os.path.join(SCRIPT_DIR, "..", "evaluation")
COMPLETENESS_PATH = os.path.join(_EVAL_DIR, "eval_completeness_results.json")
PARENT_CHILD_PATH = os.path.join(_EVAL_DIR, "eval_parent_child_results.json")


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def plot_content_completeness(data):
    """Bar chart showing coverage/accuracy % for each content check."""
    checks = [
        ("chapter_completeness", "Chapter\nCompleteness", "coverage_pct"),
        ("article_completeness", "Article\nCompleteness", "coverage_pct"),
        ("section_presence", "Section\nPresence", "coverage_pct"),
    ]

    names, values, details = [], [], []
    for key, label, metric in checks:
        if key in data:
            d = data[key]["details"]
            val = d.get(metric, 0)
            names.append(label)
            values.append(val)
            if "expected" in d and "found" in d:
                details.append(f"{d['found']}/{d['expected']}")
            elif "total" in d and "correct" in d:
                details.append(f"{d['correct']}/{d['total']}")
            elif "expected_key_sections" in d:
                details.append(f"{d['found']}/{d['expected_key_sections']}")
            else:
                details.append("")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(names))
    colors = ["#4CAF50" if v == 100 else "#FF9800" for v in values]
    bars = ax.bar(x, values, width=0.5, color=colors)

    for bar, val, detail in zip(bars, values, details):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)
        if detail:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                    detail, ha="center", va="center", fontsize=9, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Coverage / Accuracy (%)")
    ax.set_title("Content Completeness Evaluation (GDPR)")
    plt.tight_layout()

    out = os.path.join(OUTPUT_DIR, "content_completeness.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_parent_child(data):
    """Bar chart showing accuracy per relationship group + overall."""
    results = data["results"]

    groups = {
        "Chapter→Act": [r for r in results if r["id"] <= "GS-07"],
        "Article→Chapter": [r for r in results if "GS-08" <= r["id"] <= "GS-20"],
        "Section→Chapter": [r for r in results if "GS-21" <= r["id"] <= "GS-29"],
        "Article→Section": [r for r in results if "GS-30" <= r["id"] <= "GS-40"],
        "Edge Cases": [r for r in results if "GS-41" <= r["id"] <= "GS-50"],
    }

    names, accuracies, counts = [], [], []
    for group_name, group_results in groups.items():
        total = len(group_results)
        passed = sum(1 for r in group_results if r["status"] == "PASS")
        acc = (passed / total * 100) if total > 0 else 0
        names.append(group_name)
        accuracies.append(acc)
        counts.append(f"{passed}/{total}")

    summary = data["summary"]
    names.append("Overall")
    accuracies.append(summary["accuracy_pct"])
    counts.append(f"{summary['passed']}/{summary['total']}")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(names))
    colors = ["#5C6BC0"] * (len(names) - 1) + ["#4CAF50"]
    bars = ax.bar(x, accuracies, width=0.5, color=colors)

    for bar, val, count in zip(bars, accuracies, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                count, ha="center", va="center", fontsize=9, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Parent-Child Gold Standard Evaluation (50 test cases)")
    plt.tight_layout()

    out = os.path.join(OUTPUT_DIR, "parent_child_accuracy.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


def main():
    print("\nLaw Insertion — Evaluation Visualisation")
    print("-" * 40)

    completeness = load_json(COMPLETENESS_PATH)
    parent_child = load_json(PARENT_CHILD_PATH)

    plot_content_completeness(completeness)
    plot_parent_child(parent_child)

    print(f"\n  Done. Charts saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
