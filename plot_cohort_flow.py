"""Draw the NHANES cohort flow from a rebuilt MEC-derived master."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch


def build_flow(data):
    """Apply each gate sequentially so exclusions have a single place in the figure."""
    mask = pd.Series(True, index=data.index)
    rows = [("NHANES participants", len(data), "")]
    gates = [
        ("MEC examined", data["RIDSTATR"].eq(2), "Did not complete MEC examination"),
        ("Adults aged ≥18 years", data["RIDAGEYR"].ge(18), "Age <18 years or unavailable"),
        ("Valid mean SBP and DBP", data["sbp_mean"].notna() & data["dbp_mean"].notna(), "Missing valid SBP or DBP"),
        ("Positive MEC examination weight", data["weight_mec_7p2"].gt(0), "Missing or nonpositive MEC weight"),
        ("Primary cohort", ~data["RIDEXPRG"].eq(1), "Known pregnancy"),
        ("Adults with hypertension", data["hypertension"].eq(True), "Hypertension absent or unconfirmed"),
        ("Aged 30–79 years", data["RIDAGEYR"].between(30, 79), "Outside PREVENT age range"),
        ("No established clinical CVD", data["clinical_cvd"].eq(False), "Clinical CVD present or history unresolved"),
        ("Valid 10-year PREVENT-CVD score", data["prevent_status"].eq("valid") & data["prevent_cvd_10y_pct"].notna(),
         "PREVENT score unavailable"),
        ("Secondary guideline cohort", data["prevent_cvd_10y_pct"].ge(7.5), "10-year PREVENT-CVD risk <7.5%"),
    ]
    for title, criterion, exclusion in gates:
        previous = int(mask.sum())
        mask &= criterion.fillna(False)
        retained = int(mask.sum())
        rows.append((title, retained, f"{exclusion}\n(n = {previous - retained:,})"))
        expected_flag = {
            "Primary cohort": "primary_cohort",
            "Adults with hypertension": "hypertension_cohort",
            "Secondary guideline cohort": "secondary_cohort_no_sbp_floor",
        }.get(title)
        if expected_flag and not mask.equals(data[expected_flag].eq(True).fillna(False).astype(bool)):
            raise ValueError(f"Flow does not reconcile to {expected_flag}.")
    return rows


def draw_flow(rows, output):
    """Render unweighted participant counts as a publication-style vector PDF."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.25, 8.7))
    fig.subplots_adjust(left=.055, right=.95, top=.92, bottom=.105)
    fig.text(.056, .965, "NHANES cohort selection", fontsize=16, weight="bold", color="#122b3d")
    fig.text(.056, .937, "2013–March 2020 pre-pandemic   |   Unweighted participant counts",
             fontsize=9.2, color="#3b5365")
    ax.set(xlim=(0, 1), ylim=(-.52, len(rows)-.48))
    ax.axis("off")
    for index, (label, count, exclusion) in enumerate(rows):
        y = len(rows) - index - 1
        key = label in {"Primary cohort", "Secondary guideline cohort"}
        ax.add_patch(FancyBboxPatch((.04, y-.34), .51, .68, boxstyle="round,pad=0.015",
                                    facecolor="#173e56" if key else "#f3f7fa",
                                    edgecolor="#173e56" if key else "#758b99", linewidth=.8))
        display_label = label
        if label == "Adults with hypertension":
            display_label += "\nPrimary hypertension subgroup"
        if label == "Secondary guideline cohort":
            display_label += "\n10-year PREVENT-CVD risk ≥7.5%"
        ax.text(.295, y, f"{display_label}\nn = {count:,}", ha="center", va="center",
                fontsize=8.6, color="white" if key else "#122b3d", weight="bold" if key else "normal",
                linespacing=1.08)
        if index:
            mid = y+.5
            ax.annotate("", (.295, y+.365), (.295, y+.645),
                        arrowprops={"arrowstyle": "-|>", "lw": .85, "color": "#527083"})
            ax.annotate("", (.595, mid), (.295, mid),
                        arrowprops={"arrowstyle": "-", "lw": .65, "color": "#758b99"})
            ax.text(.615, mid, exclusion, va="center", fontsize=7.6, color="#304856")
    fig.text(.056, .054, "Hypertension was defined by mean SBP ≥130 mmHg, mean DBP ≥80 mmHg, or current\n"
             "antihypertensive treatment. Both cohorts include the full observed SBP range within their criteria.",
             fontsize=8.2, color="#304856", linespacing=1.45)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("nhanes_data/nhanes_master_derived.csv"))
    parser.add_argument("--output", type=Path, default=Path("NHANES_Cohort_Selection_MEC.pdf"))
    args = parser.parse_args()
    columns = ["RIDSTATR", "RIDAGEYR", "sbp_mean", "dbp_mean", "weight_mec_7p2", "RIDEXPRG",
               "hypertension", "clinical_cvd", "prevent_status", "prevent_cvd_10y_pct",
               "primary_cohort", "hypertension_cohort", "secondary_cohort_no_sbp_floor"]
    rows = build_flow(pd.read_csv(args.input, usecols=columns, low_memory=False))
    draw_flow(rows, args.output)
    for title, count, exclusion in rows:
        print(f"{title}: {count:,}" + (f" | {exclusion.replace(chr(10), ' ')}" if exclusion else ""))


if __name__ == "__main__":
    main()
