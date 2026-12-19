# Baseline 데이터셋 생성 (30프레임, stride 15)
# 동일 원본 직캠의 A/B 구간은 같은 데이터 분할에 배정

from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "blue_hour",
    "crown",
    "love_language",
    "over_the_moon",
    "run_away",
    "stick_with_you",
    "sugar_rush_ride"
]

# 동일 원본 영상의 A/B 구간을 같은 그룹에 배정
SPLITS = {
    "train": [1, 2, 3],
    "val": [4],
    "test": [5]
}


def load_raw_keypoints(path):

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

        if group["landmark"].tolist() != list(range(33)):
            raise ValueError(f"Invalid landmarks: {path.name}")

        pts = group[["x", "y", "z"]].values

        pts_seq.append(pts)

    motion = np.array(pts_seq, dtype=np.float32)

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid shape: {path.name}")

    if not np.isfinite(motion).all():
        raise ValueError(f"NaN or Inf: {path.name}")

    return motion


def create_sequences(motion):

    sequences = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE
    ):

        clip = motion[start:start + SEQ_LENGTH]

        sequences.append(
            clip.reshape(SEQ_LENGTH, 99)
        )

    return sequences


def build_dataset():

    labels = {
        name: i
        for i, name in enumerate(CLASSES)
    }

    datasets = {
        split: {
            "X": [],
            "y": [],
            "video_ids": []
        }
        for split in SPLITS
    }

    report = []

    for class_name in CLASSES:

        label = labels[class_name]

        print(f"\nClass: {class_name}")

        for split, numbers in SPLITS.items():

            for number in numbers:

                for section in ["A", "B"]:

                    name = (
                        f"{class_name}_{number:02d}_{section}"
                    )

                    path = (
                        INPUT_DIR
                        / class_name
                        / f"{name}.npz"
                    )

                    if not path.exists():
                        raise FileNotFoundError(path)

                    motion = load_raw_keypoints(path)

                    sequences = create_sequences(motion)

                    if not sequences:
                        raise ValueError(
                            f"Too short: {name}"
                        )

                    datasets[split]["X"].extend(sequences)

                    datasets[split]["y"].extend(
                        [label] * len(sequences)
                    )

                    datasets[split]["video_ids"].extend(
                        [name] * len(sequences)
                    )

                    report.append({
                        "class": class_name,
                        "video": name,
                        "split": split,
                        "frames": len(motion),
                        "sequences": len(sequences)
                    })

                    print(
                        f"  {split}: {name} | "
                        f"Frames: {len(motion)} | "
                        f"Sequences: {len(sequences)}"
                    )

    # 데이터 저장
    for split, dataset in datasets.items():

        X = np.asarray(
            dataset["X"],
            dtype=np.float32
        )

        y = np.asarray(
            dataset["y"],
            dtype=np.int64
        )

        video_ids = np.asarray(
            dataset["video_ids"]
        )

        np.save(OUTPUT_DIR / f"X_{split}.npy", X)
        np.save(OUTPUT_DIR / f"y_{split}.npy", y)

        np.save(
            OUTPUT_DIR / f"video_ids_{split}.npy",
            video_ids
        )

        print(f"\n{split.upper()}")
        print("X:", X.shape)
        print("y:", y.shape)
        print("Clips:", len(np.unique(video_ids)))

    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            labels,
            f,
            indent=2,
            ensure_ascii=False
        )

    pd.DataFrame(report).to_csv(
        OUTPUT_DIR / "dataset_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDataset created successfully!")
    print("Labels:", labels)


if __name__ == "__main__":
    build_dataset()
