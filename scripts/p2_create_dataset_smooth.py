# Gaussian 스무딩 비교 실험용 데이터셋 생성

from scipy.ndimage import gaussian_filter1d
import p2_create_dataset as base

SIGMA = 1.5

base.OUTPUT_DIR = base.ROOT / "data" / "dataset_smooth"
base.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

original_loader = base.load_raw_keypoints


def load_smoothed_keypoints(path):
    motion = original_loader(path)

    return gaussian_filter1d(
        motion,
        sigma=SIGMA,
        axis=0
    )


base.load_raw_keypoints = load_smoothed_keypoints

if __name__ == "__main__":
    print(f"Gaussian Smoothing Sigma: {SIGMA}")
    base.build_dataset()
