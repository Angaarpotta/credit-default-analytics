"""End-to-end pipeline orchestrator.

Runs every stage in order and writes metrics + figures to ``results/``:

    1. Data management   -> build & clean dataset           (src/data.py)
    2. Data mining       -> engineer features & segment      (src/features.py)
    3. Modelling         -> CV model selection & fit         (src/model.py)
    4. Evaluation        -> metrics, ROC, fairness slice     (src/evaluate.py)
    5. Decision analysis -> profit threshold & AHP ranking   (src/decision.py)

Usage:  python run_pipeline.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config, data, evaluate, features, model, decision


def main() -> None:
    print("[1/5] Data management: building and cleaning dataset...")
    df = data.build(n=10_000)
    print(f"      rows={len(df):,}  default_rate={df[config.TARGET].mean():.3f}")

    print("[2/5] Data mining: feature engineering and segmentation...")
    df = features.engineer(df)
    df, _km, _scaler = features.add_segments(df, k=4)

    print("[3/5] Modelling: cross-validated model selection...")
    cv_scores = model.cross_validate(df)
    best_kind = max(cv_scores, key=cv_scores.get)
    print(f"      CV ROC-AUC {cv_scores}  -> selected '{best_kind}'")
    X_tr, X_te, y_tr, y_te = model.split(df)
    pipe = model.build_pipeline(best_kind).fit(X_tr, y_tr)

    print("[4/5] Evaluation: metrics, figures, fairness audit...")
    metrics = evaluate.evaluate(pipe, X_te, y_te)
    metrics["cv_auc"] = cv_scores
    metrics["selected_model"] = best_kind
    evaluate.save_metrics(metrics, "model_metrics")
    evaluate.plot_roc(pipe, X_te, y_te)
    evaluate.plot_confusion(pipe, X_te, y_te)

    test_df = X_te.copy()
    test_df[config.TARGET] = y_te.values
    test_df["client_id"] = range(len(test_df))
    proba = pipe.predict_proba(X_te)[:, 1]
    test_df["prediction"] = (proba >= 0.5).astype(int)
    fairness = evaluate.fairness_slice(test_df)
    fairness.to_csv(config.METRICS / "fairness_by_sex.csv", index=False)

    print("[5/5] Decision analysis: profit threshold and AHP segment ranking...")
    best_t, curve = decision.optimise_threshold(proba, y_te.values)
    curve.to_csv(config.METRICS / "profit_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve["threshold"], curve["expected_profit"])
    ax.axvline(best_t, color="red", ls="--", label=f"optimal = {best_t:.2f}")
    ax.set_xlabel("Approval risk threshold")
    ax.set_ylabel("Expected profit")
    ax.set_title("Profit-optimal lending threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "profit_curve.png", dpi=120)
    plt.close(fig)

    seg_rank = decision.prioritise_segments(df)
    seg_rank.to_csv(config.METRICS / "segment_ranking.csv", index=False)

    summary = {
        "selected_model": best_kind,
        "test_roc_auc": round(metrics["roc_auc"], 4),
        "optimal_threshold": round(best_t, 3),
        "max_expected_profit": float(curve["expected_profit"].max()),
        "top_segment": int(seg_rank.iloc[0]["segment"]),
    }
    (config.METRICS / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nDone. Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
