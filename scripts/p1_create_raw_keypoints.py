# MediaPipe로 3D 관절 좌표 추출 및 검출 품질 확인

import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

# 프로젝트 경로 설정
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")

os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# FPS 기준 설정
TARGET_FPS = 30

mp_pose = mp.solutions.pose


def extract_3d_keypoints(video_path, dir_path, name):

    os.makedirs(dir_path, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open video")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not np.isfinite(original_fps) or original_fps <= 0:
        cap.release()
        raise RuntimeError("Invalid FPS")

    # 30 FPS를 상한으로 샘플링하며 30 FPS 미만 영상은 원래 FPS를 유지
    effective_fps = min(original_fps, TARGET_FPS)

    pose_rows = []

    source_frame_idx = 0
    frame_idx = 0
    detected_frames = 0
    low_visibility_frames = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose_model:

        pbar = tqdm(
            total=total_frames,
            desc=name,
            ascii=True
        )

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            current_frame = source_frame_idx
            source_frame_idx += 1
            pbar.update(1)

            # 유효 FPS에 맞는 원본 프레임 위치 선택
            target_frame = round(
                frame_idx * original_fps / effective_fps
            )

            if current_frame < target_frame:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            res = pose_model.process(rgb)

            if res.pose_world_landmarks:

                detected_frames += 1

                landmarks = res.pose_world_landmarks.landmark

                # 주요 관절 중 하나라도 visibility < 0.5이면 낮은 가시성 프레임으로 기록
                body_indices = [
                    11, 12, 13, 14, 15, 16,
                    23, 24, 25, 26, 27, 28
                ]

                if any(
                    landmarks[i].visibility < 0.5
                    for i in body_indices
                ):
                    low_visibility_frames += 1

                # 프레임, 관절 번호, XYZ, visibility를 기록 (Y축 부호 반전)
                for i, lm in enumerate(landmarks):

                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })

            frame_idx += 1

        pbar.close()

    cap.release()

    detection_rate = (
        detected_frames / frame_idx * 100
        if frame_idx > 0 else 0
    )

    low_visibility_rate = (
        low_visibility_frames / detected_frames * 100
        if detected_frames > 0 else 0
    )

    status = "OK"

    if not pose_rows:
        status = "FAILED"

    elif (
        detection_rate < 90
        or low_visibility_rate > 20
        or original_fps < 29.5
        or source_frame_idx < total_frames
    ):
        status = "CHECK"

    if pose_rows:

        df = pd.DataFrame(pose_rows)

        out_path = os.path.join(
            dir_path,
            f"{name}.npz"
        )

        np.savez(out_path, data=df.to_numpy())

    print(f"\nVideo: {name}")
    print(f"Original FPS: {original_fps:.2f}")
    print(f"Processed FPS: {effective_fps:.2f}")
    print(f"Processed frames: {frame_idx}")
    print(f"Detection rate: {detection_rate:.2f}%")
    print(f"Low visibility rate: {low_visibility_rate:.2f}%")
    print(f"Status: {status}")
    print("-" * 50)

    return {
        "video": name,
        "original_fps": round(original_fps, 2),
        "processed_fps": round(effective_fps, 2),
        "original_frames": total_frames,
        "decoded_frames": source_frame_idx,
        "processed_frames": frame_idx,
        "detected_frames": detected_frames,
        "detection_rate": round(detection_rate, 2),
        "low_visibility_rate": round(low_visibility_rate, 2),
        "status": status
    }


def main():

    results = []

    # 영상 하나만 먼저 실행하는 테스트 옵션
    test_mode = "--one" in sys.argv

    report_name = (
        "extraction_test.csv"
        if test_mode else "extraction_report.csv"
    )

    report_path = os.path.join(
        OUTPUT_DIR,
        report_name
    )

    for class_name in sorted(os.listdir(RAW_VIDEO_DIR)):

        class_path = os.path.join(
            RAW_VIDEO_DIR,
            class_name
        )

        if not os.path.isdir(class_path):
            continue

        save_dir = os.path.join(
            RAW_KEYPOINT_DIR,
            class_name
        )

        print(f"\nProcessing class: {class_name}")

        for filename in sorted(os.listdir(class_path)):

            if not filename.lower().endswith(".mp4"):
                continue

            video_path = os.path.join(
                class_path,
                filename
            )

            name = os.path.splitext(filename)[0]

            try:

                result = extract_3d_keypoints(
                    video_path,
                    save_dir,
                    name
                )

                result["class"] = class_name
                results.append(result)

            except Exception as e:

                print(f"[ERROR] {filename}: {e}")

                results.append({
                    "class": class_name,
                    "video": name,
                    "status": "FAILED",
                    "error": str(e)
                })

            # 영상마다 처리 결과 저장
            pd.DataFrame(results).to_csv(
                report_path,
                index=False,
                encoding="utf-8-sig"
            )

            if test_mode:
                print(f"Report saved: {report_path}")
                return

    print("\nExtraction completed!")
    print(f"Processed videos: {len(results)}")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
