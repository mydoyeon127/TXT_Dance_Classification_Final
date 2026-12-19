# 기존 검증 결과에 Class Weight 예측 추가

from pathlib import Path
import pandas as pd

from p4_compare_validation import evaluate_model

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "output"

comparison = pd.read_csv(
    OUTPUT_DIR / "validation_comparison.csv"
)

weighted = evaluate_model(
    "dataset",
    "best_mlp_weighted.pth"
)

weighted = weighted.rename(columns={
    "predicted": "predicted_weighted",
    "confidence": "confidence_weighted",
    "correct": "correct_weighted"
})

comparison = comparison.merge(
    weighted,
    on=["video", "actual"]
)

comparison.to_csv(
    OUTPUT_DIR / "validation_comparison_all.csv",
    index=False,
    encoding="utf-8-sig"
)

print(comparison.to_string(index=False))

print("\nIncorrect predictions:")

print(
    comparison[
        comparison["correct_weighted"] == False
    ][[
        "video",
        "actual",
        "predicted_weighted",
        "confidence_weighted"
    ]].to_string(index=False)
)

print("\nClass Weight Clip Accuracy:")

print(
    comparison["correct_weighted"].mean() * 100
)
