# 원본 모션과 시각화용 관절 보정 비교

from pathlib import Path
import sys
import json
import time

import numpy as np
import torch
from scipy.ndimage import median_filter, gaussian_filter1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p3_train_mlp import ActionMLP
from p2_create_dataset import load_raw_keypoints
from p4_compare_validation import SONG_NAMES, prepare_display
from utils.viser_test import PoseViser

FPS = 30
DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp_baseline.pth"

# 팔꿈치, 손목, 손 랜드마크만 보정하며 어깨는 유지한다.
ARM_INDICES = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
MEDIAN_SIZE = 3
GAUSSIAN_SIGMA = 0.6


def refine_for_display(raw, method="Median + Gaussian"):
    # 화면용 복사본의 팔 관절만 보정
    refined = np.array(raw, dtype=np.float32, copy=True)
    if refined.ndim != 3 or refined.shape[1:] != (33, 3):
        raise ValueError(f"Expected (T, 33, 3), got {refined.shape}")
    if not len(refined) or not np.isfinite(refined).all():
        raise ValueError("Motion has no frames or contains invalid coordinates.")

    arms = refined[:, ARM_INDICES, :].copy()

    # 관절 번호나 XYZ 방향을 섞지 않고 시간축만 필터링한다.
    if method in ("Median + Gaussian", "Median only"):
        arms = median_filter(
            arms, size=(MEDIAN_SIZE, 1, 1), mode="nearest"
        )
    if method in ("Median + Gaussian", "Gaussian only"):
        arms = gaussian_filter1d(
            arms, sigma=GAUSSIAN_SIGMA, axis=0, mode="nearest"
        )

    refined[:, ARM_INDICES, :] = arms
    return refined


def get_baseline_predictions():
    # 기존 Baseline 입력 배열로 검증·테스트 예측
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    model = ActionMLP(num_classes=len(labels)).to("cpu")
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()

    results = {}
    split_accuracy = {}

    for split in ("val", "test"):
        X = np.load(DATA_DIR / f"X_{split}.npy")
        y = np.load(DATA_DIR / f"y_{split}.npy")
        video_ids = np.load(DATA_DIR / f"video_ids_{split}.npy")

        with torch.no_grad():
            probabilities = torch.softmax(
                model(torch.tensor(X, dtype=torch.float32)), dim=1
            ).numpy()

        correct_count = 0
        clips = np.unique(video_ids)
        split_name = "Validation" if split == "val" else "Test"

        for video_id in clips:
            mask = video_ids == video_id
            avg_prob = probabilities[mask].mean(axis=0)
            actual = int(y[mask][0])
            predicted = int(avg_prob.argmax())
            correct = actual == predicted
            correct_count += int(correct)

            name = f"{split_name} | {video_id}"
            results[name] = {
                "video": str(video_id),
                "actual": id_to_label[actual],
                "predicted": id_to_label[predicted],
                "confidence": float(avg_prob[predicted]),
                "correct": correct,
                "split": split_name,
                "sequences": int(mask.sum()),
            }

        split_accuracy[split_name] = 100.0 * correct_count / len(clips)

    return results, split_accuracy


def load_motion(video_name):
    class_name = video_name.rsplit("_", 2)[0]
    path = ROOT / "data" / "raw_keypoints" / class_name / f"{video_name}.npz"
    return load_raw_keypoints(path)


def main():
    results, split_accuracy = get_baseline_predictions()
    options = list(results)
    initial = "Validation | sugar_rush_ride_04_B"
    if initial not in results:
        initial = options[0]

    vis = PoseViser(grid_size=1.8, grid_spacing=0.25, fps=FPS)
    server = vis.server

    # 이 비교용 뷰어는 밝은 테마로 두 골격을 표시한다.
    server.gui.configure_theme(
        dark_mode=False,
        control_width="large",
        control_layout="fixed",
        show_logo=False
    )
    server.scene.set_up_direction((0.0, 1.0, 0.0))

    vis.pose_points.visible = False
    vis.pose_lines.visible = False
    vis._init_dual_handles(offset=1.4)

    # Deeper colors remain legible on a light background.
    for points, lines, color in [
        (vis.raw_points, vis.raw_lines, [0.15, 0.40, 0.80]),
        (vis.refined_points, vis.refined_lines, [0.04, 0.55, 0.42]),
    ]:
        color = np.array(color, dtype=np.float32)
        points.colors = np.tile(color, (33, 1))
        lines.colors = np.tile(color, (len(lines.points), 2, 1))

    def reset_camera(client):
        client.camera.position = (0.0, 1.0, 4.0)
        client.camera.look_at = (0.0, 0.85, 0.0)
        client.camera.up_direction = (0.0, 1.0, 0.0)
        client.camera.fov = np.deg2rad(45)

    @server.on_client_connect
    def on_connect(client):
        reset_camera(client)

    server.scene.add_label(
        "/baseline_label", text="BASELINE / ORIGINAL",
        position=(-0.7, 1.9, 0.0)
    )
    server.scene.add_label(
        "/refined_label", text="ARM REFINEMENT / DISPLAY ONLY",
        position=(0.7, 1.9, 0.0)
    )

    server.gui.add_markdown("""
# TXT DANCE LAB

**Arm Motion Comparison**

왼쪽: Baseline 원본 / 오른쪽: 시각화용 팔 관절 보정

두 화면의 곡명 예측에는 동일한 기존 Baseline 결과를 사용합니다.
""")

    video_selector = server.gui.add_dropdown(
        "영상 선택",
        options=options,
        initial_value=initial
    )
    filter_selector = server.gui.add_dropdown(
        "시각화 보정 방식",
        options=["Median + Gaussian", "Median only", "Gaussian only"],
        initial_value="Median + Gaussian"
    )

    result_panel = server.gui.add_markdown("Loading...")

    with server.gui.add_folder("Playback"):
        play = server.gui.add_checkbox("재생", initial_value=True)
        speed = server.gui.add_slider(
            "재생 속도", min=0.25, max=2.0, step=0.25, initial_value=1.0
        )
        progress = server.gui.add_slider(
            "재생 위치 (%)", min=0, max=100, step=1, initial_value=0
        )
        camera_button = server.gui.add_button("정면 카메라 초기화")

    @camera_button.on_click
    def on_camera_click(event):
        for client in server.get_clients().values():
            reset_camera(client)

    server.gui.add_markdown(f"""
---

### Baseline Clip Accuracy

| Dataset | Accuracy |
| --- | --- |
| Validation | {split_accuracy["Validation"]:.2f}% |
| Test | {split_accuracy["Test"]:.2f}% |

Median: {MEDIAN_SIZE} frames · Gaussian sigma: {GAUSSIAN_SIGMA}

팔꿈치, 손목, 손 관절에만 시간축 필터를 적용합니다.
일시정지 후 재생 위치를 조절할 수 있습니다.
""")

    current_video = None
    current_filter = None
    raw = raw_seq = refined_seq = None
    frame = 0

    print("\nOpen the HTTP URL printed by Viser above.")

    try:
        while True:
            selected = video_selector.value
            method = filter_selector.value
            video_changed = selected != current_video

            if video_changed:
                current_video = selected
                raw = load_motion(results[selected]["video"])
                frame = 0
                progress.value = 0

            if video_changed or method != current_filter:
                current_filter = method
                refined = refine_for_display(raw, method)

                # Reuse the original alignment so both views share a reference.
                # prepare_display operates on copies in the existing viewer.
                raw_seq, refined_seq = prepare_display(raw, refined)

                result = results[selected]
                actual = SONG_NAMES.get(result["actual"], result["actual"])
                predicted = SONG_NAMES.get(result["predicted"], result["predicted"])
                status = "✅ 정답" if result["correct"] else "❌ 오답"

                result_panel.content = f"""
---

### {result["split"]} · {result["video"]}

실제 곡명: **{actual}**

Baseline 예측: **{predicted}**

예측 확률: **{result["confidence"] * 100:.2f}%**

{status}

프레임: {len(raw_seq)} / 시퀀스: {result["sequences"]}

### Display refinement

{method}

예측에는 반영되지 않는 시각화용 보정입니다.
"""

            T = len(raw_seq)

            if play.value:
                vis._update_dual_frame(raw_seq[frame], refined_seq[frame])
                progress.value = round(frame / max(T - 1, 1) * 100)
                frame = (frame + 1) % T
            else:
                frame = int(round(progress.value / 100 * (T - 1)))
                vis._update_dual_frame(raw_seq[frame], refined_seq[frame])

            time.sleep(1 / (FPS * speed.value))

    except KeyboardInterrupt:
        print("\nVisualization stopped.")


if __name__ == "__main__":
    main()
