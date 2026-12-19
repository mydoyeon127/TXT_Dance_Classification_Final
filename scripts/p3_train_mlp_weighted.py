# 클래스 가중치를 적용한 MLP 학습

from pathlib import Path
import json
import csv

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "data" / "output"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


def main():

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Experiment: Class Weight")

    # 클래스 라벨 불러오기
    with open(
        DATA_DIR / "labels.json",
        "r",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    id_to_label = {
        v: k for k, v in labels.items()
    }

    # Baseline용 학습·검증 데이터 불러오기
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    val_video_ids = np.load(
        DATA_DIR / "video_ids_val.npy"
    )

    num_classes = len(labels)

    # 학습 시퀀스 수를 기준으로 클래스 가중치 계산

    class_counts = np.bincount(
        y_train,
        minlength=num_classes
    )

    if np.any(class_counts == 0):
        raise ValueError("Empty training class")

    class_weights = (
        len(y_train)
        / (num_classes * class_counts)
    )

    print("\nClass Weights:")

    weight_report = []

    for i in range(num_classes):

        print(
            f"{id_to_label[i]} | "
            f"Samples: {class_counts[i]} | "
            f"Weight: {class_weights[i]:.4f}"
        )

        weight_report.append({
            "class": id_to_label[i],
            "samples": int(class_counts[i]),
            "weight": float(class_weights[i])
        })

    weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(device)

    # PyTorch 데이터셋과 로더 구성
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Baseline과 동일한 MLP 구조
    model = ActionMLP(
        num_classes=num_classes
    ).to(device)

    # 클래스 가중치를 적용한 학습 손실
    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    # 모델 비교용 가중치 없는 손실
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0
    best_clip_acc = 0.0

    history = []

    for epoch in range(EPOCHS):

        # 학습 모드에서 손실 계산 및 가중치 갱신
        model.train()

        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:

            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)

            # 학습 손실에 클래스 가중치 적용
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            # 비교용 가중치 없는 손실 기록
            train_loss += (
                eval_criterion(
                    logits.detach(), y
                ).item() * len(y)
            )

            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # 검증 모드에서 손실 및 예측 계산
        model.eval()

        val_loss = 0.0
        val_correct = 0

        all_probabilities = []

        with torch.no_grad():

            for X, y in val_loader:

                X, y = X.to(device), y.to(device)

                logits = model(X)

                loss = eval_criterion(logits, y)

                val_loss += loss.item() * len(y)

                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

                probabilities = torch.softmax(
                    logits, dim=1
                )

                all_probabilities.append(
                    probabilities.cpu().numpy()
                )

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)

        val_acc = val_correct / len(val_dataset)

        # 영상별 확률 평균으로 정확도 계산
        all_probabilities = np.concatenate(
            all_probabilities,
            axis=0
        )

        clip_correct = 0

        unique_videos = np.unique(
            val_video_ids
        )

        for video_id in unique_videos:

            mask = val_video_ids == video_id

            avg_prob = (
                all_probabilities[mask].mean(axis=0)
            )

            predicted = avg_prob.argmax()
            actual = y_val[mask][0]

            if predicted == actual:
                clip_correct += 1

        clip_acc = (
            clip_correct / len(unique_videos)
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f} | "
            f"Clip Acc: {clip_acc:.3f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_clip_acc": clip_acc
        })

        # Baseline과 동일한 체크포인트 선택 기준
        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_clip_acc = clip_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp_weighted.pth"
            )

    # 학습 이력 CSV 저장
    with open(
        OUTPUT_DIR / "weighted_history.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    # 클래스 가중치 CSV 저장
    with open(
        OUTPUT_DIR / "class_weights.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=weight_report[0].keys()
        )

        writer.writeheader()
        writer.writerows(weight_report)

    print("\nClass Weight experiment completed.")

    print(f"Best Epoch: {best_epoch}")

    print(
        f"Best Val Accuracy: {best_val_acc:.4f}"
    )

    print(
        f"Clip Accuracy at Best Epoch: "
        f"{best_clip_acc:.4f}"
    )

    print("Saved: weighted_history.csv")
    print("Saved: class_weights.csv")
    print("Saved: best_mlp_weighted.pth")


if __name__ == "__main__":
    main()
