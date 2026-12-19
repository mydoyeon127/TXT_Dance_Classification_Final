# 최종 Baseline 모델의 테스트 평가 및 혼동 행렬 저장

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from p3_train_mlp import ActionMLP


# 1. Settings

DATA_DIR = ROOT / "data" / "dataset"

MODEL_PATH = (
    ROOT / "checkpoints" /
    "best_mlp_baseline.pth"
)

OUTPUT_DIR = ROOT / "data" / "output"

device = torch.device("cpu")

SONG_NAMES = {
    "blue_hour": "Blue Hour",
    "crown": "Crown",
    "love_language": "Love Language",
    "over_the_moon": "Over The Moon",
    "run_away": "Run Away",
    "stick_with_you": "Stick With You",
    "sugar_rush_ride": "Sugar Rush Ride"
}


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 2. Load test dataset

    with open(
        DATA_DIR / "labels.json",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    id_to_label = {
        v: k for k, v in labels.items()
    }

    class_ids = sorted(id_to_label.keys())

    class_names = [
        SONG_NAMES[id_to_label[i]]
        for i in class_ids
    ]

    X = np.load(DATA_DIR / "X_test.npy")
    y = np.load(DATA_DIR / "y_test.npy")

    video_ids = np.load(
        DATA_DIR / "video_ids_test.npy"
    )

    # 3. Load existing Baseline model

    model = ActionMLP(
        num_classes=len(labels)
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    # 4. Sequence-level prediction

    with torch.no_grad():

        logits = model(
            torch.tensor(
                X,
                dtype=torch.float32
            ).to(device)
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        ).cpu().numpy()

    sequence_predictions = probabilities.argmax(
        axis=1
    )

    sequence_accuracy = (
        sequence_predictions == y
    ).mean() * 100

    # 5. Video-level prediction

    results = []

    video_true = []
    video_pred = []

    for video_id in np.unique(video_ids):

        mask = video_ids == video_id

        avg_prob = probabilities[mask].mean(
            axis=0
        )

        predicted = int(avg_prob.argmax())
        actual = int(y[mask][0])

        video_true.append(actual)
        video_pred.append(predicted)

        results.append({
            "video": video_id,
            "actual": id_to_label[actual],
            "predicted": id_to_label[predicted],
            "confidence": float(avg_prob[predicted]),
            "sequences": int(mask.sum()),
            "correct": predicted == actual
        })

    results = pd.DataFrame(results)

    video_accuracy = (
        results["correct"].mean() * 100
    )

    # 6. Print evaluation results

    print("\n" + "=" * 55)

    print("TXT DANCE CLASSIFICATION")
    print("FINAL BASELINE TEST RESULTS")

    print("=" * 55)

    print(f"Classes: {len(labels)}")
    print(f"Test sequences: {len(X)}")
    print(f"Test videos: {len(results)}")

    print(
        f"\nSequence Accuracy: "
        f"{sequence_accuracy:.2f}%"
    )

    print(
        f"Video Accuracy: "
        f"{video_accuracy:.2f}%"
    )

    print(
        f"Correct videos: "
        f"{results['correct'].sum()}"
        f"/{len(results)}"
    )

    print("\nVideo-level predictions:\n")

    print(results.to_string(index=False))

    # 7. Save prediction results

    results.to_csv(
        OUTPUT_DIR / "test_baseline_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = pd.DataFrame([{
        "model": "Baseline",
        "test_sequences": len(X),
        "test_videos": len(results),
        "correct_videos": int(
            results["correct"].sum()
        ),
        "sequence_accuracy": sequence_accuracy,
        "video_accuracy": video_accuracy
    }])

    summary.to_csv(
        OUTPUT_DIR / "test_baseline_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 8. Classification report

    report = classification_report(
        video_true,
        video_pred,
        labels=class_ids,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / "test_classification_report.csv",
        encoding="utf-8-sig"
    )

    print("\nClassification Report:\n")

    print(
        classification_report(
            video_true,
            video_pred,
            labels=class_ids,
            target_names=class_names,
            zero_division=0
        )
    )

    # 9. Video-level confusion matrix

    cm = confusion_matrix(
        video_true,
        video_pred,
        labels=class_ids
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        "Baseline MLP - Test Confusion Matrix\n"
        f"Video Accuracy: {video_accuracy:.2f}%",
        fontsize=15,
        pad=20
    )

    ax.set_xlabel(
        "Predicted Class",
        fontsize=12
    )

    ax.set_ylabel(
        "Actual Class",
        fontsize=12
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    matrix_path = (
        OUTPUT_DIR /
        "test_confusion_matrix.png"
    )

    plt.savefig(
        matrix_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 10. Misclassified videos

    failed = results[
        results["correct"] == False
    ]

    print("\nMisclassified videos:\n")

    if len(failed) == 0:
        print("No misclassified videos.")
    else:
        print(failed.to_string(index=False))

    failed.to_csv(
        OUTPUT_DIR / "test_failed_cases.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 55)
    print("Evaluation completed.")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"Confusion matrix: {matrix_path}")
    print("=" * 55)


if __name__ == "__main__":
    main()
