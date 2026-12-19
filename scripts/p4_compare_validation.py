# Baseline과 Smoothing의 검증 영상 예측 비교

from pathlib import Path
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from p3_train_mlp import ActionMLP
from p2_create_dataset import load_raw_keypoints
from utils.viser_test import PoseViser


SIGMA = 1.5
FPS = 30

device = torch.device("cpu")

SONG_NAMES = {
    "blue_hour": "Blue Hour (553)",
    "crown": "Crown",
    "love_language": "Love Language",
    "over_the_moon": "Over The Moon",
    "run_away": "Run Away (943)",
    "stick_with_you": "Stick With You",
    "sugar_rush_ride": "Sugar Rush Ride"
}


# 1. Evaluate validation dataset

def evaluate_model(dataset_name, model_name):

    data_dir = ROOT / "data" / dataset_name

    with open(
        data_dir / "labels.json",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    id_to_label = {
        v: k for k, v in labels.items()
    }

    X = np.load(data_dir / "X_val.npy")
    y = np.load(data_dir / "y_val.npy")

    video_ids = np.load(
        data_dir / "video_ids_val.npy"
    )

    model = ActionMLP(
        num_classes=len(labels)
    ).to(device)

    model.load_state_dict(
        torch.load(
            ROOT / "checkpoints" / model_name,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    with torch.no_grad():

        logits = model(
            torch.tensor(X, dtype=torch.float32)
        )

        probabilities = torch.softmax(
            logits, dim=1
        ).numpy()

    results = []

    for video_id in np.unique(video_ids):

        mask = video_ids == video_id

        avg_prob = probabilities[mask].mean(axis=0)

        predicted = avg_prob.argmax()
        actual = y[mask][0]

        results.append({
            "video": video_id,
            "actual": id_to_label[actual],
            "predicted": id_to_label[predicted],
            "confidence": float(avg_prob[predicted]),
            "correct": predicted == actual
        })

    return pd.DataFrame(results)


# 2. Load raw and smoothed motions

def load_motion_pair(video_name):

    class_name = video_name.rsplit("_", 2)[0]

    path = (
        ROOT / "data" / "raw_keypoints"
        / class_name / f"{video_name}.npz"
    )

    raw = load_raw_keypoints(path)

    smooth = gaussian_filter1d(
        raw,
        sigma=SIGMA,
        axis=0
    )

    return raw, smooth


# 3. Position skeletons for visualization

def prepare_display(raw, smooth):

    raw = raw.copy()
    smooth = smooth.copy()

    # Common center
    center_x = np.median(
        (raw[:, 23, 0] + raw[:, 24, 0]) / 2
    )

    center_z = np.median(
        (raw[:, 23, 2] + raw[:, 24, 2]) / 2
    )

    # Common ground height
    feet = [27, 28, 29, 30, 31, 32]

    ground = min(
        np.min(raw[:, feet, 1]),
        np.min(smooth[:, feet, 1])
    )

    for motion in [raw, smooth]:

        motion[:, :, 0] -= center_x
        motion[:, :, 1] -= ground
        motion[:, :, 2] -= center_z

        # Display coordinate adjustment
        motion[:, :, 2] *= -1

        # Move first skeleton to the left
        motion[:, :, 0] -= 0.7

    return raw, smooth


# 4. Main

def main():

    baseline = evaluate_model(
        "dataset",
        "best_mlp_baseline.pth"
    )

    smooth = evaluate_model(
        "dataset_smooth",
        "best_mlp_smooth.pth"
    )

    comparison = baseline.merge(
        smooth,
        on=["video", "actual"],
        suffixes=("_baseline", "_smooth")
    )

    print(comparison.to_string(index=False))

    output_path = (
        ROOT / "data" / "output"
        / "validation_comparison.csv"
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    comparison.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 5. Initialize Viser

    vis = PoseViser(
        grid_size=1.8,
        grid_spacing=0.25,
        fps=FPS
    )

    server = vis.server

    server.gui.configure_theme(
        dark_mode=True,
        control_width="large",
        control_layout="fixed",
        show_logo=False
    )

    server.scene.set_up_direction(
        (0.0, 1.0, 0.0)
    )

    # Hide original single skeleton
    vis.pose_points.visible = False
    vis.pose_lines.visible = False

    # Initialize dual skeletons
    vis._init_dual_handles(offset=1.4)

    # Baseline colors
    vis.raw_points.colors = np.tile(
        np.array([[0.38, 0.65, 1.0]]),
        (33, 1)
    )

    vis.raw_lines.colors = np.tile(
        np.array([[0.38, 0.65, 1.0]]),
        (len(vis.raw_lines.points), 2, 1)
    )

    # Smoothing colors
    vis.refined_points.colors = np.tile(
        np.array([[0.30, 0.95, 0.75]]),
        (33, 1)
    )

    vis.refined_lines.colors = np.tile(
        np.array([[0.30, 0.95, 0.75]]),
        (len(vis.refined_lines.points), 2, 1)
    )

    # 6. Camera

    def reset_camera(client):

        client.camera.position = (
            0.0, 1.0, 4.0
        )

        client.camera.look_at = (
            0.0, 0.85, 0.0
        )

        client.camera.up_direction = (
            0.0, 1.0, 0.0
        )

        client.camera.fov = np.deg2rad(45)

    @server.on_client_connect
    def on_connect(client):
        reset_camera(client)

    # 7. Scene labels

    server.scene.add_label(
        "/baseline_label",
        text="BASELINE",
        position=(-0.7, 1.9, 0)
    )

    server.scene.add_label(
        "/smooth_label",
        text="GAUSSIAN SMOOTHING",
        position=(0.7, 1.9, 0)
    )

    # 8. User interface

    server.gui.add_markdown("""
# TXT DANCE LAB

3D Pose-based Song Classification

**Validation Mode**

7 Songs / 14 Validation Clips

---
""")

    video_options = comparison["video"].tolist()

    video_selector = server.gui.add_dropdown(
        "분석 영상 선택",
        options=video_options,
        initial_value=video_options[0]
    )

    result_panel = server.gui.add_markdown(
        "Loading prediction results..."
    )

    with server.gui.add_folder("Playback"):

        play = server.gui.add_checkbox(
            "재생",
            initial_value=True
        )

        speed = server.gui.add_slider(
            "재생 속도",
            min=0.25,
            max=2.0,
            step=0.25,
            initial_value=1.0
        )

        progress = server.gui.add_slider(
            "재생 위치 (%)",
            min=0,
            max=100,
            step=1,
            initial_value=0
        )

        camera_button = server.gui.add_button(
            "정면 카메라 초기화"
        )

    @camera_button.on_click
    def on_camera_click(event):

        for client in server.get_clients().values():
            reset_camera(client)

    baseline_acc = (
        comparison["correct_baseline"].mean() * 100
    )

    smooth_acc = (
        comparison["correct_smooth"].mean() * 100
    )

    server.gui.add_markdown(f"""
---

### Overall Validation

| Model | Clip Accuracy |
| --- | --- |
| Baseline | {baseline_acc:.2f}% |
| Smoothing | {smooth_acc:.2f}% |

Gaussian sigma = {SIGMA}

---
재생 위치는 일시정지 후 조절할 수 있습니다.
""")

    # 9. Interactive playback

    current_video = None
    frame = 0

    raw_seq = None
    smooth_seq = None

    print("\nOpen the HTTP URL printed by Viser above.")

    try:

        while True:

            selected_video = video_selector.value

            # Change selected video
            if selected_video != current_video:

                current_video = selected_video
                frame = 0
                progress.value = 0

                raw, smooth = load_motion_pair(
                    current_video
                )

                raw_seq, smooth_seq = prepare_display(
                    raw, smooth
                )

                result = comparison[
                    comparison["video"] == current_video
                ].iloc[0]

                actual = SONG_NAMES[result["actual"]]

                b_name = SONG_NAMES[
                    result["predicted_baseline"]
                ]

                s_name = SONG_NAMES[
                    result["predicted_smooth"]
                ]

                b_prob = (
                    result["confidence_baseline"] * 100
                )

                s_prob = (
                    result["confidence_smooth"] * 100
                )

                b_status = (
                    "✅ 정답"
                    if result["correct_baseline"]
                    else "❌ 오답"
                )

                s_status = (
                    "✅ 정답"
                    if result["correct_smooth"]
                    else "❌ 오답"
                )

                result_panel.content = f"""
---

### 실제 정답

## {actual}

영상: {current_video}

프레임: {len(raw_seq)}

---

### 🔵 BASELINE

**{b_name}**

예측 확률: **{b_prob:.2f}%**

{b_status}

---

### 🟢 SMOOTHING

**{s_name}**

예측 확률: **{s_prob:.2f}%**

{s_status}
"""

            T = len(raw_seq)

            if play.value:

                vis._update_dual_frame(
                    raw_seq[frame],
                    smooth_seq[frame]
                )

                progress.value = round(
                    frame / max(T - 1, 1) * 100
                )

                frame = (frame + 1) % T

            else:

                frame = int(
                    round(
                        progress.value / 100 * (T - 1)
                    )
                )

                vis._update_dual_frame(
                    raw_seq[frame],
                    smooth_seq[frame]
                )

            time.sleep(
                1 / (FPS * speed.value)
            )

    except KeyboardInterrupt:

        print("Visualization stopped.")


if __name__ == "__main__":
    main()
