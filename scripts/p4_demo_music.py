# Viser 안무 분류 데모 및 선택적 음원 동기화
# 화면용 보정과 음원 재생은 모델 예측에 영향을 주지 않음

from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, gaussian_filter1d

from p4_demo import (
    FPS, DISPLAY_NAMES, SONG_OPTIONS, SPLITS, FILTERS, CLIP_ORDER,
    selection_key, next_clip, PoseViser, get_baseline_predictions,
    load_motion, refine_for_display, prepare_display, MEDIAN_SIZE,
    GAUSSIAN_SIGMA,
)

ROOT = Path(__file__).resolve().parent.parent
AUDIO_RATE = 48000

GROUND_MODES = (
    "앉은 자세 접지 (자동)",
    "기존 바닥 정렬",
    "항상 발 접지",
)


def align_display_ground(original, refined, mode):
    # 화면용 두 골격의 높이 정렬 (실제 접촉을 판정하지 않음)
    if mode == GROUND_MODES[1]:
        return original, refined

    left = np.array(original, copy=True)
    right = np.array(refined, copy=True)

    feet = [27, 28, 29, 30, 31, 32]
    floor_gap = np.min(left[:, feet, 1], axis=1)

    if mode == GROUND_MODES[2]:
        # Reposition both skeletons together; keep all joint angles intact.
        offset = floor_gap
    else:
        hip_y = (left[:, 23, 1] + left[:, 24, 1]) * 0.5
        ankle_y = np.minimum(left[:, 27, 1], left[:, 28, 1])

        leg_lengths = []
        for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
            length = (
                np.linalg.norm(left[:, hip] - left[:, knee], axis=1)
                + np.linalg.norm(left[:, knee] - left[:, ankle], axis=1)
            )
            leg_lengths.append(length)
        typical_leg = float(np.median(np.stack(leg_lengths)))
        if not np.isfinite(typical_leg) or typical_leg <= 1e-6:
            return original, refined

        leg_reach = (hip_y - ankle_y) / typical_leg
        # Smooth transition: standing stays untouched, a deeply bent
        # crouching pose moves down to the floor.
        weight = np.clip((0.85 - leg_reach) / 0.30, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)
        offset = np.maximum(floor_gap, 0.0) * weight
        offset = median_filter(offset, size=3, mode="nearest")
        offset = gaussian_filter1d(offset, sigma=0.6, mode="nearest")
        # Do not push the unmodified feet through the ground.
        offset = np.minimum(np.maximum(offset, 0.0),
                            np.maximum(floor_gap, 0.0))

    left[:, :, 1] -= offset[:, None]
    right[:, :, 1] -= offset[:, None]
    return left, right



class PlaybackClock:
    # 화면과 음원에서 사용하는 공통 재생 시간

    def __init__(self):
        self.state = (0.0, time.perf_counter(), 1.0, False)

    def position(self, now=None):
        if now is None:
            now = time.perf_counter()
        pos, anchor, speed, playing = self.state
        return pos + max(0.0, now - anchor) * speed if playing else pos

    def set(self, *, position=None, speed=None, playing=None):
        now = time.perf_counter()
        _, _, old_speed, old_playing = self.state
        pos = self.position(now) if position is None else float(position)
        self.state = (
            max(0.0, pos), now,
            old_speed if speed is None else float(speed),
            old_playing if playing is None else bool(playing),
        )


def choose_ffmpeg():
    # 패키지에 포함된 FFmpeg를 우선 사용하고 시스템 FFmpeg도 지원한다.
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def decode_audio(ffmpeg, path, duration, rate=AUDIO_RATE):
    # 원본 영상의 음원을 스테레오 PCM으로 변환
    if not ffmpeg:
        return None, "FFmpeg을 찾을 수 없음"
    if not path.is_file():
        return None, "원본 MP4 파일 없음"

    cmd = [
        ffmpeg, "-loglevel", "error", "-i", str(path), "-vn",
        "-ac", "2", "-ar", str(rate), "-f", "f32le", "pipe:1",
    ]
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=20, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"음원 읽기 실패: {exc}"

    if result.returncode != 0 or not result.stdout:
        # 음원이 없거나 읽기 실패해도 골격 시연을 유지한다.
        return None, "원본 음원 없음 또는 디코딩 실패"

    samples = np.frombuffer(result.stdout, dtype="<f4")
    if samples.size < 4 or samples.size % 2:
        return None, "음원 데이터가 비어 있음"

    samples = samples.reshape(-1, 2)
    if not np.isfinite(samples).all():
        return None, "유효하지 않은 음원 데이터"
    peak = float(np.abs(samples).max())
    print(f"Audio: {path.name} | {len(samples) / rate:.2f}s | peak={peak:.4f}")
    if peak < 1e-6:
        return None, "원본 음원이 무음"
    return samples, "원본 MP4 음원 연결"


def sample_audio(samples, source_time, speed, rate, frames, volume, duration):
    # 재생 위치와 속도에 맞춰 음원 샘플링
    out = np.zeros((frames, 2), dtype=np.float32)
    if samples is None or len(samples) < 2:
        return out
    # Interpolate rather than discontinuously cutting successive samples.
    times = source_time + np.arange(frames, dtype=np.float64) * speed / rate
    positions = times * rate
    valid = (
        (times >= 0) & (times < duration)
        & (positions >= 0) & (positions < len(samples) - 1)
    )
    if valid.any():
        indices = positions[valid].astype(np.int64)
        fraction = (positions[valid] - indices).astype(np.float32)[:, None]
        out[valid] = (
            samples[indices] * (1.0 - fraction)
            + samples[indices + 1] * fraction
        ) * volume
    return np.clip(out, -1.0, 1.0)


class LocalAudio:
    # PC 오디오 장치에서 PCM 재생 (장치 지연이 발생할 수 있음)

    def __init__(self, clock):
        self.clock = clock
        self.sd = None
        self.rate = AUDIO_RATE
        self.error = None
        self.playback_error = None
        self.ffmpeg = choose_ffmpeg()
        self.last_key = None
        self.buffer = None
        self.active = False

    def open(self):
        try:
            import sounddevice as sd
            self.sd = sd
        except Exception as exc:
            self.error = f"sounddevice 연결 실패: {exc}"

    def stop(self):
        if self.sd is not None and self.active:
            try:
                self.sd.stop()
            except Exception as exc:
                print(f"Audio stop: {exc}")
        self.active = False
        self.last_key = None
        self.buffer = None

    def sync(self, samples, enabled, volume, duration):
        _, _, speed, playing = self.clock.state
        if not playing or not enabled or samples is None or volume <= 0 or self.sd is None:
            self.stop()
            return

        key = (id(samples), float(speed), float(volume), float(duration))
        if self.last_key == key:
            return

        # Freeze source time while preparing/restarting audio.
        position = min(self.clock.position(), duration)
        self.stop()
        self.last_key = key
        self.playback_error = None
        if position >= duration:
            return

        self.clock.set(position=position, playing=False)
        try:
            remaining = max(0.0, min(duration, len(samples) / self.rate) - position)
            frames = int(np.ceil(remaining * self.rate / speed))
            if frames <= 0:
                return
            self.buffer = np.ascontiguousarray(
                sample_audio(samples, position, speed, self.rate, frames,
                             volume, duration),
                dtype=np.float32,
            )
            # 로컬 PC 오디오 장치에서 PCM 데이터를 재생한다.
            self.sd.play(self.buffer, self.rate, blocking=False)
            self.active = True
            print(f"Audio playing | pos={position:.2f}s | speed={speed:.2f}x | volume={volume:.0%}")
        except Exception as exc:
            self.playback_error = f"음악 재생 실패: {exc}"
            print(self.playback_error)
        finally:
            self.clock.set(position=position, speed=speed, playing=True)

    def close(self):
        self.stop()


def load_fps_table():
    # 재추출 보고서의 FPS 우선 사용
    output = ROOT / "data" / "output"
    for filename in ("extraction_report_after.csv", "extraction_report.csv"):
        path = output / filename
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
            return {
                str(row["video"]): float(row["processed_fps"])
                for _, row in df.iterrows()
                if np.isfinite(row["processed_fps"]) and row["processed_fps"] > 0
            }
        except Exception:
            continue
    return {}


def load_pose_timeline(video_name, raw, fps_table):
    # 원본 프레임 번호로 재생 시간축 복원
    class_name = video_name.rsplit("_", 2)[0]
    path = ROOT / "data" / "raw_keypoints" / class_name / f"{video_name}.npz"
    fps = float(fps_table.get(video_name, FPS))

    with np.load(path, allow_pickle=True) as data:
        frames = np.unique(np.asarray(data["data"][:, 0], dtype=np.float64))
    if len(frames) != len(raw) or not np.isfinite(frames).all():
        raise ValueError(f"Frame numbers do not match pose array: {video_name}")

    frame_times = frames / fps
    duration = float(frame_times[-1] + 1.0 / fps)
    return frame_times, duration, fps


def frame_at_time(frame_times, position):
    # 검출이 누락된 구간은 마지막 검출 자세를 유지한다.
    index = np.searchsorted(frame_times, position, side="right") - 1
    return int(np.clip(index, 0, len(frame_times) - 1))


def main():
    print("Loading existing Baseline checkpoint...")
    results, accuracy = get_baseline_predictions()

    missing = [
        selection_key(split, song, part)
        for split in SPLITS
        for song, part in CLIP_ORDER
        if selection_key(split, song, part) not in results
    ]
    if missing:
        raise ValueError("Missing evaluation clips: " + ", ".join(missing))

    fps_table = load_fps_table()
    clock = PlaybackClock()
    audio = LocalAudio(clock)
    audio.open()
    if audio.error:
        print("Audio unavailable:", audio.error)

    vis = PoseViser(grid_size=1.8, grid_spacing=0.25, fps=FPS)
    server = vis.server
    server.gui.configure_theme(
        dark_mode=True, control_width="large",
        control_layout="fixed", show_logo=False,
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
        "/original", text="ORIGINAL", position=(-0.7, 1.9, 0.0)
    )
    server.scene.add_label(
        "/refined", text="DISPLAY REFINEMENT", position=(0.7, 1.9, 0.0)
    )

    server.gui.add_markdown("""
# TXT DANCE LAB

**3D 안무 분류**

🔵 왼쪽 원본 동작 / 🟢 오른쪽 시각화용 보정 동작
""")
    split = server.gui.add_dropdown(
        "평가 데이터", options=list(SPLITS),
        initial_value="최종 평가 (Test)",
    )
    song = server.gui.add_dropdown(
        "곡명", options=SONG_OPTIONS, initial_value=SONG_OPTIONS[0]
    )
    part = server.gui.add_dropdown(
        "안무 구간", options=["A", "B"], initial_value="A"
    )
    result_panel = server.gui.add_markdown("예측 결과를 불러오는 중...")

    start_all = server.gui.add_button("전체 14개 구간 처음부터 재생")
    auto_next = server.gui.add_checkbox("다음 구간 자동 재생", initial_value=False)
    play = server.gui.add_checkbox("재생", initial_value=False)
    speed = server.gui.add_slider(
        "재생 속도", min=0.25, max=2.0, step=0.25, initial_value=1.0
    )
    progress = server.gui.add_slider(
        "재생 위치 (%)", min=0.0, max=100.0, step=0.1, initial_value=0.0
    )
    music = server.gui.add_checkbox("음악 재생", initial_value=audio.error is None)
    volume = server.gui.add_slider(
        "음량 (%)", min=0, max=100, step=5, initial_value=65
    )
    audio_panel = server.gui.add_markdown("음원 확인 중...")

    with server.gui.add_folder("화면 설정"):
        filter_selector = server.gui.add_dropdown(
            "팔 관절 보정", options=list(FILTERS),
            initial_value="Median + Gaussian",
        )
        ground_selector = server.gui.add_dropdown(
            "바닥 정렬", options=list(GROUND_MODES),
            initial_value=GROUND_MODES[0],
        )
        camera_button = server.gui.add_button("정면 카메라 초기화")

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

오른쪽 팔 관절 보정 및 양쪽 공통 바닥 정렬은 화면 표시용입니다. 모델 입력은 그대로 유지합니다.

자동 접지는 앉은 자세를 추정해 높이를 조절합니다. 실제 점프가 있는 구간은 기존 바닥 정렬로 확인할 수 있습니다.

Median {MEDIAN_SIZE}프레임 · Gaussian σ={GAUSSIAN_SIGMA}

음악은 Python을 실행한 PC 스피커에서 재생됩니다.
재생을 일시정지하면 재생 위치를 조절할 수 있습니다.
""")

    current_key = current_filter = current_ground = None
    raw = original_display = refined_display = None
    frame_times = None
    duration = 1.0
    samples = None
    clip_audio_status = ""
    shown_audio_status = None
    last_progress = 0.0
    last_frame = -1

    print("\nOpen the actual HTTP URL printed by Viser above.")
    print("Music plays through the local PC audio device.")
    print("Press '전체 14개 구간 처음부터 재생' to start the demo.")

    try:
        while True:
            if start_requested:
                start_requested = False
                song.value, part.value = CLIP_ORDER[0]
                auto_next.value = True
                play.value = True
                current_key = None

            key = selection_key(split.value, song.value, part.value)
            method = FILTERS[filter_selector.value]
            ground_mode = ground_selector.value
            changed = key != current_key

            if changed:
                current_key = key
                # 다음 영상 로딩 중 기존 음원과 재생 시간축을 멈춘다.
                clock.set(position=0.0, playing=False)
                audio.stop()
                audio.playback_error = None

                result = results[key]
                raw = load_motion(result["video"])
                frame_times, duration, fps = load_pose_timeline(
                    result["video"], raw, fps_table
                )

                class_name = result["video"].rsplit("_", 2)[0]
                mp4 = (
                    ROOT / "data" / "raw_videos" / class_name
                    / f"{result['video']}.mp4"
                )
                if audio.error:
                    samples, clip_audio_status = None, audio.error
                else:
                    samples, clip_audio_status = decode_audio(
                        audio.ffmpeg, mp4, duration, audio.rate
                    )

                actual = DISPLAY_NAMES[result["actual"]]
                predicted = DISPLAY_NAMES[result["predicted"]]
                status = "✅ 정분류" if result["correct"] else "❌ 오분류"
                number = CLIP_ORDER.index((song.value, part.value)) + 1
                mode = "최종 평가" if result["split"] == "Test" else "모델 검증"
                result_panel.content = f"""
---

### {mode} · {number}/14

실제 곡명

## {actual}

예측 곡명

## {predicted}

**{status} · {result["confidence"] * 100:.2f}%**

{len(raw)}프레임 · {result["sequences"]}개 시퀀스

---
"""
                progress.value = 0.0
                last_progress = 0.0
                last_frame = -1

            if changed or method != current_filter or ground_mode != current_ground:
                current_filter = method
                current_ground = ground_mode
                original_display, refined_display = prepare_display(
                    raw, refine_for_display(raw, method)
                )
                original_display, refined_display = align_display_ground(
                    original_display, refined_display, ground_mode
                )
                last_frame = -1

            # 재생 위치 및 속도 변경 시 공유 시간축을 갱신한다.
            _, _, old_speed, old_playing = clock.state
            if changed:
                clock.set(position=0.0, speed=speed.value, playing=play.value)
            elif old_speed != speed.value or old_playing != play.value:
                clock.set(speed=speed.value, playing=play.value)

            if not play.value and abs(progress.value - last_progress) > 0.05:
                clock.set(position=duration * progress.value / 100.0)
                last_progress = progress.value

            enabled = music.value and audio.error is None and samples is not None
            audio.sync(samples, enabled, volume.value / 100.0, duration)

            message = f"**음원 상태:** {clip_audio_status}"
            if audio.playback_error:
                message = f"**음원 상태:** {audio.playback_error}"
            elif samples is not None:
                if not music.value or volume.value == 0:
                    message += " · 음소거"
                elif audio.active:
                    message += " · 재생 중"
                else:
                    message += " · 대기"
            if message != shown_audio_status:
                audio_panel.content = message
                shown_audio_status = message

            pos = min(clock.position(), duration)
            frame = frame_at_time(frame_times, pos)
            if frame != last_frame:
                vis._update_dual_frame(
                    original_display[frame], refined_display[frame]
                )
                last_frame = frame

            if play.value:
                wanted = round(100.0 * pos / duration, 1)
                if wanted != last_progress:
                    progress.value = wanted
                    last_progress = wanted

                if pos >= duration:
                    audio.stop()
                    if auto_next.value:
                        following = next_clip(song.value, part.value)
                        if following is None:
                            clock.set(position=duration, playing=False)
                            auto_next.value = False
                            play.value = False
                        else:
                            clock.set(position=duration, playing=False)
                            song.value, part.value = following
                    else:
                        clock.set(position=0.0)
                        progress.value = 0.0
                        last_progress = 0.0

            # Fixed polling frequency. Motion and sound use SOURCE TIME,
            # not the number of times this Python loop has executed.
            time.sleep(1 / 60)

    except KeyboardInterrupt:
        print("\nDemo stopped.")
    finally:
        audio.close()


if __name__ == "__main__":
    main()
