# Viser 안무 분류 데모 (무음)

import time

import numpy as np

from p4_compare_refinement import (
    FPS, SONG_NAMES, PoseViser, get_baseline_predictions,
    load_motion, refine_for_display, prepare_display,
    MEDIAN_SIZE, GAUSSIAN_SIGMA,
)

# 학습 데이터셋과 동일한 7개 클래스 및 원본 번호 분할을 사용한다.
CLASSES = list(SONG_NAMES)
DISPLAY_NAMES = {
    "blue_hour": "Blue Hour",
    "crown": "Crown",
    "love_language": "Love Language",
    "over_the_moon": "Over The Moon",
    "run_away": "Run Away",
    "stick_with_you": "Stick With You",
    "sugar_rush_ride": "Sugar Rush Ride",
}
SONG_OPTIONS = [DISPLAY_NAMES[c] for c in CLASSES]
SONG_KEYS = {name: key for key, name in DISPLAY_NAMES.items()}
SPLITS = {
    "최종 평가 (Test)": ("Test", "05"),
    "모델 검증 (Validation)": ("Validation", "04"),
}
FILTERS = {
    "Median + Gaussian": "Median + Gaussian",
    "Median (순간 튐 완화)": "Median only",
    "Gaussian (부드럽게)": "Gaussian only",
}
CLIP_ORDER = [(song, part) for song in SONG_OPTIONS for part in ("A", "B")]


def selection_key(split, song, part):
    split_name, number = SPLITS[split]
    return f"{split_name} | {SONG_KEYS[song]}_{number}_{part}"


def next_clip(song, part):
    index = CLIP_ORDER.index((song, part)) + 1
    return CLIP_ORDER[index] if index < len(CLIP_ORDER) else None


def main():
    print("Loading the existing Baseline checkpoint and datasets...")
    results, accuracy = get_baseline_predictions()

    # 시연 시작 전 검증·테스트 클립이 모두 있는지 검사한다.
    missing = [
        selection_key(split, song, part)
        for split in SPLITS
        for song, part in CLIP_ORDER
        if selection_key(split, song, part) not in results
    ]
    if missing:
        raise ValueError("Missing evaluation clips: " + ", ".join(missing))

    vis = PoseViser(grid_size=1.8, grid_spacing=0.25, fps=FPS)
    server = vis.server
    server.gui.configure_theme(
        dark_mode=True,
        control_width="large",
        control_layout="fixed",
        show_logo=False,
    )
    server.scene.set_up_direction((0.0, 1.0, 0.0))

    vis.pose_points.visible = False
    vis.pose_lines.visible = False
    vis._init_dual_handles(offset=1.4)

    for points, lines, color in [
        (vis.raw_points, vis.raw_lines, (0.38, 0.65, 1.0)),
        (vis.refined_points, vis.refined_lines, (0.30, 0.95, 0.75)),
    ]:
        rgb = np.array(color, dtype=np.float32)
        points.colors = np.tile(rgb, (33, 1))
        lines.colors = np.tile(rgb, (len(lines.points), 2, 1))

    def reset_camera(client):
        client.camera.position = (0.0, 1.0, 4.0)
        client.camera.look_at = (0.0, 0.85, 0.0)
        client.camera.up_direction = (0.0, 1.0, 0.0)
        client.camera.fov = np.deg2rad(45)

    @server.on_client_connect
    def on_connect(client):
        reset_camera(client)

    server.scene.add_label(
        "/original", text="ORIGINAL",
        position=(-0.7, 1.9, 0.0),
    )
    server.scene.add_label(
        "/refined", text="DISPLAY REFINEMENT",
        position=(0.7, 1.9, 0.0),
    )

    server.gui.add_markdown("""
# TXT DANCE LAB

**3D 안무 분류**

🔵 왼쪽 원본 동작

🟢 오른쪽 시각화용 보정 동작
""")

    # 곡명과 A/B 구간으로 시연 대상을 선택한다.
    split = server.gui.add_dropdown(
        "평가 데이터",
        options=list(SPLITS),
        initial_value="최종 평가 (Test)",
    )
    song = server.gui.add_dropdown(
        "곡명",
        options=SONG_OPTIONS,
        initial_value=SONG_OPTIONS[0],
    )
    part = server.gui.add_dropdown(
        "안무 구간", options=["A", "B"], initial_value="A",
    )

    result_panel = server.gui.add_markdown("예측 결과를 불러오는 중...")

    # 전체 재생은 7곡의 A/B 구간을 순서대로 실행한다.
    start_all = server.gui.add_button("전체 14개 구간 처음부터 재생")
    auto_next = server.gui.add_checkbox("다음 구간 자동 재생", initial_value=False)
    play = server.gui.add_checkbox("재생", initial_value=True)
    speed = server.gui.add_slider(
        "재생 속도", min=0.25, max=2.0, step=0.25, initial_value=1.0,
    )
    progress = server.gui.add_slider(
        "재생 위치 (%)", min=0, max=100, step=0.1, initial_value=0.0,
    )

    with server.gui.add_folder("화면 설정"):
        filter_selector = server.gui.add_dropdown(
            "팔 관절 보정",
            options=list(FILTERS),
            initial_value="Median + Gaussian",
        )
        camera_button = server.gui.add_button("정면 카메라 초기화")

    # 버튼 콜백은 재생 요청만 기록하고 실제 갱신은 메인 루프에서 처리한다.
    start_requested = False

    @start_all.on_click
    def on_start_all(event):
        nonlocal start_requested
        start_requested = True

    @camera_button.on_click
    def on_camera_click(event):
        for client in server.get_clients().values():
            reset_camera(client)

    server.gui.add_markdown(f"""
---

**최종 분류 모델: Baseline MLP**

- 모델 검증: {accuracy["Validation"]:.2f}%
- 최종 평가: {accuracy["Test"]:.2f}%

오른쪽의 보정은 화면 표시용으로만 사용합니다.
예측 모델과 입력 데이터에는 적용하지 않습니다.

Median {MEDIAN_SIZE}프레임 · Gaussian σ={GAUSSIAN_SIGMA}

재생을 일시정지하면 재생 위치를 조절할 수 있습니다.
""")

    current_key = None
    current_filter = None
    raw = original_display = refined_display = None
    frame = 0

    print("\nOpen the HTTP URL printed by Viser above.")

    try:
        while True:
            if start_requested:
                start_requested = False
                song.value, part.value = CLIP_ORDER[0]
                auto_next.value = True
                play.value = True
                current_key = None  # Restart even if already on the first clip.

            key = selection_key(split.value, song.value, part.value)
            method = FILTERS[filter_selector.value]
            changed = key != current_key

            if changed:
                current_key = key
                raw = load_motion(results[key]["video"])
                frame = 0
                progress.value = 0.0

            if changed or method != current_filter:
                current_filter = method
                refined = refine_for_display(raw, method)
                original_display, refined_display = prepare_display(raw, refined)

            if changed:
                result = results[key]
                actual = DISPLAY_NAMES[result["actual"]]
                predicted = DISPLAY_NAMES[result["predicted"]]
                status = "✅ 정분류" if result["correct"] else "❌ 오분류"
                clip_number = CLIP_ORDER.index((song.value, part.value)) + 1
                mode = "최종 평가" if result["split"] == "Test" else "모델 검증"

                result_panel.content = f"""
---

### {mode} · {clip_number}/14

실제 곡명

## {actual}

예측 곡명

## {predicted}

**{status} · {result["confidence"] * 100:.2f}%**

{len(raw)}프레임 · {result["sequences"]}개 시퀀스

---
"""

            T = len(original_display)

            if play.value:
                frame = min(max(frame, 0), T - 1)
                vis._update_dual_frame(
                    original_display[frame], refined_display[frame]
                )
                progress.value = round(100 * frame / max(T - 1, 1), 1)

                if frame < T - 1:
                    frame += 1
                elif auto_next.value:
                    following = next_clip(song.value, part.value)
                    if following is None:
                        # 전체 재생은 마지막 클립에서 종료한다.
                        auto_next.value = False
                        play.value = False
                    else:
                        song.value, part.value = following
                else:
                    frame = 0
            else:
                frame = int(round(progress.value / 100 * (T - 1)))
                vis._update_dual_frame(
                    original_display[frame], refined_display[frame]
                )

            time.sleep(1 / (FPS * speed.value))

    except KeyboardInterrupt:
        print("\nDemo stopped.")


if __name__ == "__main__":
    main()
