"""
Recompute the kv_* features in Data.xlsx using the updated 14-marker
KATHAREVOUSA_PATTERNS (διό and διότι now counted as separate markers).

Effects:
  - kv_dio is now exclusively the rate of διό; a new kv_dioti column is
    added for διότι.
  - kv_index is now the unweighted mean of the fourteen per-token rates
    (was thirteen). Numerically: new = old * 13 / 14, exactly.
  - All other kv_* columns and the kv_ou_den_ratio are unchanged.

Output:
  - Data.xlsx is updated in place; a timestamped backup is saved next to
    it with the original 13-marker values for safety.
"""

from datetime import datetime
from pathlib import Path
import re
import shutil

import pandas as pd

# Reuse the updated patterns from the main pipeline script
import sys
HERE = Path(r"scripts")
sys.path.insert(0, str(HERE))
from Stylometrics_Greek_Parliament_Diachronic import KATHAREVOUSA_PATTERNS

DATA_XLSX = Path(r"data/Data.xlsx")


def kv_features_for_text(text: str) -> dict:
    """Recompute the kv_* features for a single document."""
    text = str(text)
    n_tokens = max(1, len(re.findall(r"\w+", text, flags=re.UNICODE)))

    counts = {name: len(p.findall(text)) for name, p in KATHAREVOUSA_PATTERNS.items()}
    rates = {f"kv_{k}": v / n_tokens for k, v in counts.items()}

    # ou/δεν ratio (unchanged definition)
    ou = len(re.findall(r"\bο?υχ?\b", text, flags=re.IGNORECASE))
    den = len(re.findall(r"\bδεν\b", text, flags=re.IGNORECASE))
    rates["kv_ou_den_ratio"] = ou / max(1, den)

    # Composite is the unweighted mean of the per-token rates excluding
    # the ou/δεν ratio (now over 14 markers, not 13).
    composite_keys = [k for k in rates if k != "kv_ou_den_ratio"]
    rates["kv_index"] = (sum(rates[k] for k in composite_keys)
                         / max(1, len(composite_keys)))
    return rates


def main():
    df = pd.read_excel(DATA_XLSX, sheet_name=0)
    print(f"Loaded {len(df)} rows from {DATA_XLSX.name}")

    # Backup
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = DATA_XLSX.with_name(f"Data_pre_kv14_{ts}.xlsx")
    shutil.copy2(DATA_XLSX, backup)
    print(f"Backup written to: {backup}")

    # Recompute kv_* for every row
    rec = df["text"].astype(str).map(kv_features_for_text)
    rec_df = pd.DataFrame(rec.tolist())

    # Show before/after for the index value on a few documents
    if "kv_index" in df.columns:
        before = df["kv_index"]
        after = rec_df["kv_index"]
        comparison = pd.DataFrame({
            "kv_index_old (13 markers)": before,
            "kv_index_new (14 markers)": after,
            "ratio (new/old)": (after / before.replace(0, float("nan"))).round(4),
        })
        print("\nBefore/after sample (first 5 rows):")
        print(comparison.head().to_string())
        # Check the ratio is close to 13/14 = 0.9286
        valid = comparison["ratio (new/old)"].dropna()
        print(f"\nMean ratio across corpus: {valid.mean():.4f} "
              f"(expected 13/14 = {13/14:.4f})")

    # Replace kv_* columns
    drop_cols = [c for c in df.columns if c.startswith("kv_")]
    print(f"\nReplacing {len(drop_cols)} existing kv_* columns; "
          f"adding {len(rec_df.columns) - len(drop_cols)} new column(s).")
    df = df.drop(columns=drop_cols)
    for col in rec_df.columns:
        df[col] = rec_df[col].values

    # Write back
    df.to_excel(DATA_XLSX, index=False)
    print(f"\nUpdated {DATA_XLSX} (kv_index now uses 14 markers).")
    print("All other columns are unchanged.")


if __name__ == "__main__":
    main()
