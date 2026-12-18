"""Summarise the HUMAN rubric scores (2 teammates, 1-5 per criterion).

How the raters work (independently, without talking):
  open eval/human/rubric_sheet.csv, read each question with its lecture page, and fill
  rater1_* (or rater2_*) with a score 1-5:
    grounded      - is the question supported by the cited lecture page?
    correct       - is the marked key really the right answer (and the only right one)?
    clear         - is it well written and unambiguous?
    difficulty_ok - does it match the requested difficulty?
Run:  python scripts/score_rubric.py   -> eval/human/rubric_results.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import bc_config as C

CRITERIA = ["grounded", "correct", "clear", "difficulty_ok"]


def score(path=C.HUMAN_EVAL_DIR / "rubric_sheet.csv"):
    sheet = pd.read_csv(path)
    rows = []
    for c in CRITERIA:
        r1 = pd.to_numeric(sheet[f"rater1_{c}"], errors="coerce")
        r2 = pd.to_numeric(sheet[f"rater2_{c}"], errors="coerce")
        both = r1.notna() & r2.notna()
        if both.sum() == 0:
            rows.append({"criterion": c, "status": "PENDING - not scored yet"})
            continue
        a, b = r1[both].astype(int), r2[both].astype(int)
        rows.append({"criterion": c, "status": "scored", "items": int(both.sum()),
                     "rater1_mean": round(a.mean(), 2), "rater2_mean": round(b.mean(), 2),
                     "mean": round((a.mean() + b.mean()) / 2, 2),
                     "exact_agreement": round((a == b).mean(), 2),
                     "agreement_within_1": round(((a - b).abs() <= 1).mean(), 2),
                     "weighted_kappa": round(cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5]), 2)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = score()
    result.to_csv(C.HUMAN_EVAL_DIR / "rubric_results.csv", index=False)
    print(result.to_string(index=False))
