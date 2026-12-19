# 개별 키포인트 영상 분류 및 시각화

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser
from importlib import import_module

# 기존 Baseline 모델 구조 불러오기
ActionMLP = import_module("p3_train_mlp").ActionMLP

# 학습된 Baseline 모델 및 라벨 경로
MODEL_PATH = ROOT / "checkpoints" / "best_mlp_baseline.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# 학습에 사용하지 않은 Test 영상
INPUT_PATH = (
    ROOT / "data" / "raw_keypoints" /
    "blue_hour" / "blue_hour_05_A.npz"
)

SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(path):

    if path.suffix == ".npy":
        # 처리된 좌표 배열: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(
            f"Invalid processed data shape: {motion.shape}"
        )

    elif path.suffix == ".npz":
        # 원본 키포인트 행: (검출 프레임 수 × 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=[
                "frame", "landmark",
                "x", "y", "z", "visibility"
            ]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)


def create_sequences(motion):
    # (T, 33, 3)을 (N, 30, 99)로 변환

    sequences = []

    for start in range(
        0, len(motion) - SEQ_LENGTH + 1, STRIDE
    ):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(
            clip.reshape(SEQ_LENGTH, 99)
        )

    if not sequences:
        raise ValueError(
            "Video is shorter than 30 detected frames."
        )

    return np.asarray(
        sequences, dtype=np.float32
    )


def export_unity_csv(motion, output_path):
    # Unity 호환 CSV 저장

    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 클래스 라벨 불러오기
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {
        v: k for k, v in labels.items()
    }

    # 학습된 Baseline 모델 불러오기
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

    # 테스트 데이터 불러오기
    motion = load_raw_keypoints(INPUT_PATH)
    sequences = create_sequences(motion)

    X = torch.from_numpy(sequences).to(device)

    # 모델 예측
    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    # 전체 시퀀스의 평균 예측 확률 계산
    avg_probabilities = probabilities.mean(dim=0)

    predicted_id = avg_probabilities.argmax().item()
    predicted_label = id_to_label[predicted_id]

    # 예측 결과 출력
    print(f"\nInput: {INPUT_PATH.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")

    for i, probability in enumerate(avg_probabilities):
        print(
            f"  {id_to_label[i]}: "
            f"{probability.item():.4f}"
        )

    print(f"\nPredicted action: {predicted_label}")

    # 선택적 Unity 호환 CSV 내보내기 (최종 Viser 시연에는 불필요)
    OUTPUT_PATH = (
        ROOT / "data" / "output" /
        f"{INPUT_PATH.stem}_{predicted_label}.csv"
    )

    export_unity_csv(motion, OUTPUT_PATH)

    # Viser 시각화
    vis = PoseViser(fps=30)

    vis.server.gui.add_text(
        "Predicted Action",
        initial_value=predicted_label,
        disabled=True
    )

    vis.server.gui.add_number(
        "Confidence",
        initial_value=float(
            avg_probabilities[predicted_id].item()
        ),
        disabled=True
    )

    vis.play_sequence(motion)


if __name__ == "__main__":
    main()
