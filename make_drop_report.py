#!/usr/bin/env python3
"""Build a report-ready list of the training cases that were dropped, with the reason for each.

Input  --drop_list : text file, one case id per line, optional manual note after '#', e.g.
                         BraTS2021_01333   # visual check: edema not labelled on FLAIR
--flagged  : audit/flagged.csv produced by audit_dataset.py (automatic reasons + statistics)
Output: <out>.csv and <out>.md (Markdown table to paste into the report)
"""
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop_list", default="audit/final_drop.txt")
    ap.add_argument("--flagged", default="audit/flagged.csv")
    ap.add_argument("--audit_all", default="audit/audit_all.csv")
    ap.add_argument("--out", default="audit/dropped_cases_report")
    a = ap.parse_args()

    notes = {}
    for ln in Path(a.drop_list).read_text().splitlines():
        cid, _, note = ln.partition("#")
        if cid.strip():
            notes[cid.strip()] = note.strip()

    info = {}
    for path in (a.audit_all, a.flagged):  # flagged rows override (they carry reasons)
        if Path(path).exists():
            with open(path) as f:
                for r in csv.DictReader(f):
                    info[r["id"]] = r

    rows = []
    for cid, note in notes.items():
        r = info.get(cid, {})
        if r.get("split") and r["split"] != "train":
            print(f"[WARN] {cid} is in the {r['split']} split - only training cases should be dropped")
        reason = "; ".join(x for x in [r.get("reasons", ""), note] if x) or "(no reason given)"
        rows.append({
            "case_id": cid,
            "split": r.get("split", "?"),
            "audit_flag": r.get("severity", "") or "manual",
            "reason": reason,
            "train_WT_dice": r.get("train_wt_dice", ""),
            "tumor_voxels": r.get("wt_vox", ""),
        })

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case_id"])
        w.writeheader()
        w.writerows(rows)
    md = [f"Dropped training cases: {len(rows)} (validation and test sets unchanged)", "",
          "| # | Case ID | Flag | Reason | Train WT Dice | Tumor voxels |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        d = f"{float(r['train_WT_dice']):.2f}" if r["train_WT_dice"] not in ("", None) else "-"
        md.append(f"| {i} | {r['case_id']} | {r['audit_flag']} | {r['reason']} | {d} | {r['tumor_voxels'] or '-'} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nsaved {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
