"""
NER-Kavach landslide risk model trainer.

Usage
-----
  # 1) No real data yet: trains on physics-inspired SYNTHETIC data (demo only)
  python train_model.py

  # 2) With real data (recommended): CSV with these columns
  #    rainfall_mm, soil_moisture, slope_angle, road_cut_proximity,
  #    historical_events, landslide   (landslide = 1 if a slide occurred, else 0)
  python train_model.py --data my_landslide_data.csv

Output: landslide_model.joblib (model + feature list + metrics) and
        landslide_model_report.json (human-readable evaluation).
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

FEATURES = [
    "rainfall_mm",          # rainfall in the last 24 h (mm)
    "soil_moisture",        # soil saturation (%)
    "slope_angle",          # degrees
    "road_cut_proximity",   # metres from the nearest hill cutting
    "historical_events",    # past slides recorded in this grid cell
]
LABEL = "landslide"

# Physical sense constraints: more rain / moisture / slope / history => more risk,
# being farther from a road cut => less risk. This stops the model from learning
# nonsense (e.g. "more rain lowers risk") from small or noisy data.
MONOTONIC_CST = [1, 1, 1, -1, 1]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_synthetic(n: int, seed: int) -> pd.DataFrame:
    """Synthetic data. Realistic-looking distributions, probabilistic labels.

    NOTE: the labelling rule below is an assumption, not measured reality.
    A model trained on this learns the rule, so its scores only demonstrate
    the pipeline. Replace with real landslide inventory data for real use.
    """
    rng = np.random.default_rng(seed)

    # Heavy rain is rare: skewed distribution, not uniform
    rain = np.clip(rng.gamma(shape=1.6, scale=45, size=n) + 5, 5, 400)
    # Wetter days -> wetter soil, with natural variation
    moisture = np.clip(35 + 0.15 * rain + rng.normal(0, 10, n), 15, 98)
    slope = np.clip(rng.normal(35, 12, n), 5, 70)
    road = np.clip(rng.lognormal(mean=np.log(80), sigma=0.9, size=n), 3, 800)
    hist = np.clip(rng.poisson(1.5, n), 0, 5)

    rain_n = rain / 350
    moist_n = moisture / 100
    slope_n = (slope - 10) / 55
    road_n = np.exp(-road / 100)  # risk decays with distance from the cutting
    hist_n = hist / 5

    logit = (
        -9.0
        + 8.0 * rain_n
        + 2.5 * moist_n
        + 2.0 * slope_n
        + 1.2 * road_n
        + 1.2 * hist_n
        + 4.0 * rain_n * slope_n  # heavy rain on steep slopes is worse than additive
    )
    prob = sigmoid(logit)
    label = (rng.random(n) < prob).astype(int)  # random outcome => real uncertainty

    return pd.DataFrame(
        {
            "rainfall_mm": rain,
            "soil_moisture": moisture,
            "slope_angle": slope,
            "road_cut_proximity": road,
            "historical_events": hist,
            LABEL: label,
        }
    )


def load_real(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [LABEL] if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: CSV is missing columns: {missing}")
    before = len(df)
    df = df[FEATURES + [LABEL]].dropna()
    df[LABEL] = df[LABEL].astype(int)
    print(f"Loaded {len(df)} usable rows ({before - len(df)} dropped for missing values).")
    pos = int(df[LABEL].sum())
    if len(df) < 300 or pos < 30:
        print(
            f"WARNING: only {len(df)} rows / {pos} landslides. "
            "Results will be unreliable; collect more events and non-events."
        )
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV of real observations (see top of file)")
    ap.add_argument("--samples", type=int, default=8000, help="synthetic rows if no --data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="landslide_model.joblib")
    args = ap.parse_args()

    if args.data:
        df = load_real(args.data)
        data_source = f"real:{args.data}"
    else:
        print("No --data given: using SYNTHETIC data (demo only, not real accuracy).")
        df = make_synthetic(args.samples, args.seed)
        data_source = "synthetic"

    X, y = df[FEATURES], df[LABEL]
    print(f"Rows: {len(df)} | landslide rate: {y.mean():.1%}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=args.seed
    )

    def new_model():
        return HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.06,
            max_iter=300,
            l2_regularization=1.0,
            min_samples_leaf=30,
            monotonic_cst=MONOTONIC_CST,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=args.seed,
        )

    # Honest evaluation on data the model has never seen
    model = new_model().fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, p_te)
    ap_score = average_precision_score(y_te, p_te)
    brier = brier_score_loss(y_te, p_te)
    cm = confusion_matrix(y_te, (p_te >= 0.5).astype(int))
    cv_auc = cross_val_score(
        new_model(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=args.seed),
        scoring="roc_auc",
    )

    perm = permutation_importance(
        model, X_te, y_te, scoring="roc_auc", n_repeats=8, random_state=args.seed
    )
    importance = {
        f: round(float(v), 4) for f, v in sorted(zip(FEATURES, perm.importances_mean), key=lambda t: -t[1])
    }

    print("\n--- Evaluation on held-out test set ---")
    print(f"ROC-AUC            : {auc:.3f}   (5-fold CV: {cv_auc.mean():.3f} +/- {cv_auc.std():.3f})")
    print(f"Average precision  : {ap_score:.3f}   (baseline = landslide rate {y_te.mean():.3f})")
    print(f"Brier score        : {brier:.3f}   (lower is better; probability quality)")
    print(f"Confusion matrix @0.5 [[TN FP],[FN TP]]:\n{cm}")
    print("Permutation importance (drop in AUC):")
    for f, v in importance.items():
        print(f"  {f:20s} {v:.4f}")

    if data_source == "synthetic":
        print(
            "\nNOTE: these scores only show how well the model recovers the *assumed* "
            "synthetic rule. They say nothing about real-world accuracy."
        )

    # Final model uses ALL data
    final_model = new_model().fit(X, y)

    bundle = {
        "model": final_model,
        "features": FEATURES,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "n_rows": int(len(df)),
        "metrics": {
            "roc_auc": round(float(auc), 4),
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "average_precision": round(float(ap_score), 4),
            "brier": round(float(brier), 4),
        },
    }
    joblib.dump(bundle, args.out)

    with open("landslide_model_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {**{k: v for k, v in bundle.items() if k != "model"}, "importance": importance},
            f, indent=2,
        )
    print(f"\nSaved model to {args.out} and report to landslide_model_report.json")

    # Sanity check: the 4 demo corridors + the simulator's default slider values
    demo = pd.DataFrame(
        [
            [85, 55, 48, 25, 4],
            [120, 68, 52, 15, 5],
            [60, 45, 55, 10, 5],
            [40, 40, 44, 40, 3],
            [280, 88, 48, 25, 4],
        ],
        columns=FEATURES,
    )
    demo["risk_%"] = (final_model.predict_proba(demo[FEATURES])[:, 1] * 100).round(1)
    print("\nSanity check (zones 1-4 at default weather, then zone 1 at 280 mm / 88%):")
    print(demo.to_string(index=False))


if __name__ == "__main__":
    main()