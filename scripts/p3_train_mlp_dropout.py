# Dropout 적용 MLP 비교 실험

from pathlib import Path
import json
import csv

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "data" / "output"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3


# 1. MLP + Dropout

class ActionMLP(nn.Module):

    def __init__(self, input_size=30 * 99, num_classes=7):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(input_size, 128),
            nn.Sequential(
                nn.ReLU(),
                nn.Dropout(DROPOUT_RATE)
            ),

            nn.Linear(128, 64),
            nn.Sequential(
                nn.ReLU(),
                nn.Dropout(DROPOUT_RATE)
            ),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# 2. Training

def main():

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Experiment: Dropout")
    print("Dropout Rate:", DROPOUT_RATE)

    # 클래스 라벨 불러오기
    with open(
        DATA_DIR / "labels.json",
        "r",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    # Baseline용 학습·검증 데이터 불러오기
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    val_video_ids = np.load(
        DATA_DIR / "video_ids_val.npy"
    )

    print("Classes:", len(labels))
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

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

    model = ActionMLP(
        num_classes=len(labels)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0
    best_clip_acc = 0.0

    history = []

    for epoch in range(EPOCHS):

        # 학습 모드: Dropout 활성화

        model.train()

        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:

            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)

            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # 검증 모드: Dropout 비활성화

        model.eval()

        val_loss = 0.0
        val_correct = 0

        all_probabilities = []

        with torch.no_grad():

            for X, y in val_loader:

                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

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

        train_acc = (
            train_correct / len(train_dataset)
        )

        val_acc = (
            val_correct / len(val_dataset)
        )

        # 영상별 softmax 확률 평균으로 검증 영상 정확도 계산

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

        # epoch별 결과 출력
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

        # 검증 시퀀스 정확도가 상승할 때 체크포인트 저장
        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_clip_acc = clip_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp_dropout.pth"
            )

    # 3. Save training history

    history_path = (
        OUTPUT_DIR / "dropout_history.csv"
    )

    with open(
        history_path,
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

    print("\nDropout experiment completed.")

    print(f"Dropout Rate: {DROPOUT_RATE}")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Val Accuracy: {best_val_acc:.4f}")

    print(
        f"Clip Accuracy at Best Epoch: "
        f"{best_clip_acc:.4f}"
    )

    print(f"History saved: {history_path}")
    print("Model saved: best_mlp_dropout.pth")


if __name__ == "__main__":
    main()

