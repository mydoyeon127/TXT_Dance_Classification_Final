# 검출에 문제가 있었던 영상 6개 재추출
# 재추출 실패 시 기존 키포인트 유지

import os
import shutil
import tempfile
import pandas as pd

from p1_create_raw_keypoints import extract_3d_keypoints

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")

BEFORE_CSV = os.path.join(
    OUTPUT_DIR, "extraction_report_before.csv"
)

AFTER_CSV = os.path.join(
    OUTPUT_DIR, "extraction_report_after.csv"
)

# 다시 추출할 영상 6개
retry_list = [
    ("crown", "crown_01_A"),
    ("crown", "crown_01_B"),
    ("crown", "crown_02_A"),
    ("crown", "crown_02_B"),
    ("sugar_rush_ride", "sugar_rush_ride_02_A"),
    ("stick_with_you", "stick_with_you_05_B"),
]


def main():

    report = pd.read_csv(BEFORE_CSV)

    success_count = 0

    for class_name, name in retry_list:

        video_path = os.path.join(
            RAW_VIDEO_DIR, class_name, name + ".mp4"
        )

        save_dir = os.path.join(
            RAW_KEYPOINT_DIR, class_name
        )

        os.makedirs(save_dir, exist_ok=True)

        print("\n" + "=" * 50)
        print(f"Retry: {name}")
        print("=" * 50)

        if not os.path.exists(video_path):
            print(f"Video not found: {video_path}")
            continue

        mask = (
            (report["video"] == name)
            & (report["class"] == class_name)
        )

        if mask.sum() != 1:
            print("Report row not found or duplicated")
            continue

        try:
            with tempfile.TemporaryDirectory() as temp_dir:

                result = extract_3d_keypoints(
                    video_path, temp_dir, name
                )

                result["class"] = class_name

                if (
                    result["decoded_frames"] < result["original_frames"]
                    or result["detected_frames"] == 0
                ):
                    print("Retry failed. Original data preserved.")
                    continue

                new_file = os.path.join(
                    temp_dir, name + ".npz"
                )

                final_file = os.path.join(
                    save_dir, name + ".npz"
                )

                shutil.copy2(new_file, final_file)

                # 기존 CSV에서 해당 영상 결과만 업데이트
                for key, value in result.items():
                    if key in report.columns:
                        report.loc[mask, key] = value

                success_count += 1

                print(f"Completed: {name}")

                # 영상 하나가 끝날 때마다 결과 저장
                report.to_csv(
                    AFTER_CSV,
                    index=False,
                    encoding="utf-8-sig"
                )

        except Exception as e:
            print(f"Error: {e}")

    report.to_csv(
        AFTER_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nRetry completed")
    print(f"Success: {success_count}/6")
    print(f"Total report rows: {len(report)}")
    print(f"Saved: {AFTER_CSV}")


if __name__ == "__main__":
    main()
