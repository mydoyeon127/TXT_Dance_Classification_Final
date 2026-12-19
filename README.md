# TXT DANCE Classification

투모로우바이투게더(TXT) 연준의 안무에서 추출한 3D 관절 좌표를 바탕으로 7개 곡을 분류하는 AI & Machine Learning 기말 프로젝트이다. 학습에 사용하지 않은 테스트 직캠을 분류하고 Viser에서 실제 곡명, 예측 곡명, 확신도 및 원본/보정 골격을 함께 시각화한다.

## 1. 데이터셋

| 클래스 ID | 곡명 | 라벨 |
|---:|---|---|
| 0 | Blue Hour (553) | `blue_hour` |
| 1 | Crown | `crown` |
| 2 | Love Language | `love_language` |
| 3 | Over The Moon | `over_the_moon` |
| 4 | Run Away (943) | `run_away` |
| 5 | Stick With You | `stick_with_you` |
| 6 | Sugar Rush Ride | `sugar_rush_ride` |

각 곡당 연준의 직캠 5개를 확보하고 각 원본에서 A/B 안무 클립을 구성하여 총 35개 원본, 70개 클립을 사용했다. 정확한 원본 링크와 분할 정보는 [video_sources.csv](video_sources.csv)에 정리했다. 연준의 실제 안무를 비교하는 목적상 동일 인물로 대상을 제한했고, 공연을 직접 촬영하기 어려워 별도의 05번 직캠을 테스트에 배정했다.

| 분할 | 원본 번호 | 원본 수 | 클립 수 | 시퀀스 수 |
|---|---|---:|---:|---:|
| Train | 01~03 | 21 | 42 | 455 |
| Validation | 04 | 7 | 14 | 154 |
| Test | 05 | 7 | 14 | 150 |
| 합계 | 01~05 | 35 | 70 | 759 |

동일 원본 직캠의 A/B 구간은 반드시 같은 분할에 둔다. 시퀀스 추출 후 무작위로 분할하지 않는다. 테스트는 모델 선택이나 학습에 사용하지 않았다.

- 관절 추출: MediaPipe Pose world landmarks 33개, 3차원 좌표(XYZ), 30 FPS 상한(낮은 FPS는 유지), 기본 랜드마크 스무딩 사용
- 원본 NPZ: `data` 배열의 각 행은 `frame, landmark, x, y, z, visibility`
- 입력: 검출된 프레임의 XYZ 좌표, 30프레임 × 99특징 (= 2,970개 값), stride 15
- 영상 라벨: 원본 곡명. 비슷한 자세가 등장하더라도 원본 곡명을 정답으로 사용한다.
- 별도 입력 스무딩 실험: Gaussian sigma=1.5(시간축)
- 원본 영상 자체, 음원 및 제출용 데모 MP4는 저장소에 포함하지 않는다. 기존 키포인트로 분류와 시각화를 재현한다.

## 2. 실행 환경

최종 실행 환경은 Windows, Python 3.9.12이다. 주요 라이브러리의 사용 버전은 다음과 같다.

| 라이브러리 | 버전 |
|---|---|
| Python | 3.9.12 |
| PyTorch | 2.8.0 |
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| MediaPipe | 0.10.21 |
| SciPy | 1.13.1 |
| Viser | 1.1.1 |
| scikit-learn | 1.6.1 |
| Matplotlib | 3.9.4 |

터미널에서 저장소의 루트(이 문서와 `scripts/` 폴더가 있는 위치)로 이동한 다음 Python 3.9 환경을 활성화하고 아래 명령을 실행한다.

```bash
python --version
python -m pip install -r requirements.txt
```

`requirements.txt`는 실제 사용 환경에서 프로젝트에 필요한 패키지와 버전을 기재한 것이다. OpenCV는 충돌을 피하기 위해 `opencv-contrib-python`만 설치하도록 정리했다. 음악 데모에는 sounddevice 및 imageio-ffmpeg도 사용한다.

## 3. 기존 학습 모델로 바로 실행 (권장)

기존 체크포인트를 사용하므로 재학습할 필요가 없다. 먼저 아래 파일이 있는지 확인한다.

- `checkpoints/best_mlp_baseline.pth`
- `data/dataset/labels.json`
- `data/dataset/X_test.npy`, `y_test.npy`, `video_ids_test.npy`
- Viser 실행 시에는 `data/dataset/`의 검증 데이터(`X_val.npy`, `y_val.npy`, `video_ids_val.npy`) 및 `data/raw_keypoints/`의 해당 클립이 추가로 필요하다.

### 3.1 테스트 정확도 및 혼동 행렬 재현

```bash
python scripts/p4_evaluate_test.py
```

최종 Baseline 체크포인트를 CPU로 불러와 테스트 정확도, 예측, 확신도, 클래스별 지표를 계산한다. 출력은 `data/output/`에 저장된다. 기존 평가 결과 파일은 새로 계산된 결과로 갱신될 수 있으나 체크포인트는 변경하지 않는다.

| 지표 | 최종 테스트 결과 |
|---|---:|
| 시퀀스 정확도 | 81.33% (122/150) |
| 영상 단위 정확도 | 92.86% (13/14) |
| Macro F1 | 0.92 |

유일한 영상 단위 오분류는 `love_language_05_A`를 Over The Moon으로 예측한 사례(평균 softmax 확률 30.74%)이다.

### 3.2 Viser 시각화 (무음)

```bash
python scripts/p4_demo.py
```

터미널에 Viser가 표시하는 **실제 HTTP 접속 주소**를 브라우저에 입력한다. 접속 포트는 실행 환경에 따라 달라질 수 있다.

- 기본적으로 최종 평가(Test)에서 곡명과 A/B 구간을 선택할 수 있다.
- 전체 재생 버튼으로 7곡의 14개 테스트 클립을 순차 재생한다.
- 왼쪽은 Baseline 입력에 기반한 원본 골격이며 오른쪽은 화면용으로 팔 관절을 보정한 골격이다.
- 실제 곡명, 예측 곡명, 정오분류 및 평균 softmax 확률(확신도)을 표시한다.
- Validation으로 전환하여 04번 클립의 예측도 확인할 수 있다.
- 종료하려면 실행 중인 터미널에서 `Ctrl+C`를 누른다.

### 3.3 음악을 포함한 최종 데모 (선택)

```bash
python scripts/p4_demo_music.py
```

최종 시연 파일에는 원본 영상의 로컬 음원 재생 및 재생 시간 동기화 기능, 접지 모드가 포함되어 있다. 음악은 모델 입력에 포함되지 않는다.

음악 재생을 하려면 원본 안무 클립 MP4를 본인의 PC에 준비하여 `data/raw_videos/<label>/<label>_05_A.mp4`와 같은 기존 파일명/폴더 규칙에 맞춰 배치해야 한다. 원본 영상과 음원은 공개 저장소에 올리지 않는다. 원본이 없거나 오디오 연결이 실패하면 음원 상태 안내와 함께 골격 시연은 계속할 수 있다. 음원은 브라우저가 아니라 Python을 실행하는 PC의 오디오 장치에서 재생된다.

## 4. 모델 및 실험

### 4.1 Baseline 모델

`Flatten(30×99) → Linear(2970,128) → ReLU → Linear(128,64) → ReLU → Linear(64,7)`

- 손실 함수: CrossEntropyLoss
- 최적화: Adam, learning rate 0.001
- batch size: 16, epochs: 30
- seed: 42 (NumPy, PyTorch)
- 체크포인트 저장 기준: 검증 시퀀스 정확도가 처음 최고값에 도달한 epoch
- 영상 단위 예측: 같은 클립의 시퀀스별 softmax 확률을 평균한 뒤 argmax

### 4.2 검증 결과

| 모델 | 비교 요소 | 저장 epoch | 시퀀스 정확도 | 영상 정확도 |
|---|---|---:|---:|---:|
| Baseline | 별도 Gaussian 전처리 없음 | 24 | 75.32% | **92.86% (13/14)** |
| Smoothing | 입력 Gaussian sigma=1.5 | 26 | 76.62% | 85.71% (12/14) |
| Class Weight | 클래스별 가중 학습 손실 | 25 | 75.97% | 85.71% (12/14) |
| Dropout | 은닉층 Dropout=0.3 | 26 | 76.62% | 85.71% (12/14) |

프로젝트의 목표는 영상 전체의 곡명 분류이므로 검증 영상 정확도를 우선하여 Baseline을 선택했다. 스무딩은 검증 시퀀스 정확도를 소폭 높였지만 영상 단위 정확도는 하락했다. 빠른 관절 변화가 안무를 구별하는 단서였을 가능성이 있다. 이는 실험 결과에 대한 해석이며 인과관계를 별도 실험으로 증명한 것은 아니다.

Viser에서는 원본 모션의 팔 관절 떨림과 튐이 관찰되어 화면용 median(3) + Gaussian(sigma=0.6) 필터를 팔 관절 복사본에만 적용했다. 화면용 접지 정렬도 예측에 사용하지 않는다. 모델 추론 및 평가 결과는 Baseline 입력과 체크포인트를 그대로 이용한다.

검증 데이터가 14개 영상으로 적고 단일 seed로 실험했으므로 작은 성능 차이에 대한 통계적 우위를 단정할 수 없다. 같은 연준의 직캠에서 평가했으며 다른 사람·각도·환경에 대한 일반화 성능은 검증하지 않았다.

### 4.3 기존 결과 그래프 생성

```bash
python scripts/p5_plot_results.py
```

기존 `baseline_history.csv`, `smooth_history.csv`, `weighted_history.csv`, `dropout_history.csv`를 읽어 아래 파일을 `data/output/`에 생성한다.

- `training_loss_4models.png`
- `training_accuracy_4models.png`
- `validation_model_comparison.png`
- `validation_model_summary.csv`

## 5. 학습 단계부터 다시 실행할 경우 (선택)

주의: 아래 명령은 기존 데이터셋이나 체크포인트·학습 이력에 같은 이름으로 저장하므로 먼저 백업한다. 제출된 최종 결과를 확인할 때는 3절의 기존 체크포인트 실행을 권장한다. 운영체제, 장치, 라이브러리 설치 상태에 따라 재학습 결과가 조금 달라질 수 있다.

### 5.1 이미 추출한 키포인트에서 데이터셋 구성

```bash
python scripts/p2_create_dataset.py
python scripts/p2_create_dataset_smooth.py
```

### 5.2 4개 모델 학습

```bash
python scripts/p3_train_mlp.py
python scripts/p3_train_mlp_smooth.py
python scripts/p3_train_mlp_weighted.py
python scripts/p3_train_mlp_dropout.py
```

### 5.3 검증 비교 및 최종 평가

```bash
python scripts/p4_compare_validation.py
```

위 스크립트는 검증 비교 CSV를 저장한 후 Viser를 실행한다. 확인을 마친 뒤 `Ctrl+C`로 종료하고 추가 비교 및 그래프를 생성한다.

```bash
python scripts/p4_compare_weighted.py
python scripts/p5_plot_results.py
python scripts/p4_evaluate_test.py
```

Dropout 성능 비교는 해당 학습 이력의 저장 checkpoint epoch를 기준으로 한다.

### 5.4 원본 MP4에서 키포인트를 다시 추출할 경우

(원본 MP4를 별도로 준비한 경우에만 실행한다.)

```bash
python scripts/p1_create_raw_keypoints.py
```

`--one` 옵션을 주면 한 영상만 시험 추출한다. 초기 추출 과정에서 일부 직캠을 Premiere Pro로 다시 편집한 후 재추출했다. `p1_retry_keypoints.py`는 당시의 6개 클립과 `extraction_report_before.csv`를 사용하는 재추출 기록용 코드이다. 원본 편집 구간/설정 전부는 이 저장소에서 제공하지 않으므로 가능한 한 함께 제공한 NPZ를 사용한다.

## 6. 저장소 구성

```text
final_project/
├── README.md
├── requirements.txt
├── video_sources.csv
├── .gitignore
├── scripts/                      # 데이터 추출, 학습, 평가 및 시각화
├── utils/                        # Viser 공용 골격 시각화
├── checkpoints/
│   ├── best_mlp_baseline.pth
│   ├── best_mlp_smooth.pth
│   ├── best_mlp_weighted.pth
│   └── best_mlp_dropout.pth
└── data/
    ├── raw_keypoints/             # 7개 클래스 폴더, 추출한 NPZ
    ├── dataset/                  # Baseline용 X, y, video_ids, labels.json
    ├── dataset_smooth/           # Smoothing 실험용 데이터셋
    └── output/                   # 추출 이력, 실험 CSV 및 그래프
```

| 파일 | 역할 |
|---|---|
| `p1_create_raw_keypoints.py` | MediaPipe 원본 관절 추출, 품질 보고서 생성 |
| `p1_retry_keypoints.py` | 문제 영상 재추출 기록 |
| `p1_2_post_processing.py` | 초기 Unity 호환 좌표 보정 예제 (최종 실행에는 사용하지 않음) |
| `p2_create_dataset.py` | Baseline 시퀀스 데이터 생성 |
| `p2_create_dataset_smooth.py` | 스무딩 비교용 시퀀스 데이터 생성 |
| `p3_train_mlp*.py` | 4개 모델 학습 및 체크포인트 저장 |
| `p4_compare_validation.py` | Baseline/Smoothing 검증 예측 비교 |
| `p4_compare_weighted.py` | Class Weight 검증 예측 추가 |
| `p4_compare_refinement.py` | 화면용 보정 및 원본 비교 도구 |
| `p4_predict.py` | 개별 영상 분류 및 CSV 내보내기 |
| `p4_evaluate_test.py` | 확정 Baseline의 최종 테스트 평가 |
| `p4_demo.py` | 무음 Viser 데모 |
| `p4_demo_music.py` | 선택적 음원/접지 보정을 포함한 Viser 데모 |
| `p5_plot_results.py` | 기존 결과의 그래프 생성 |

## 7. 실패 분석과 한계

- Love Language 05_A는 상체 앞에서 팔을 모으거나 뻗는 자세가 Over The Moon과 유사하여 오분류되었을 가능성이 있다. 같은 곡의 학습·검증 사례와 달리 테스트에서 구별 단서가 약하게 나타났다고 해석했다.
- Crown 05_A의 앉은 동작 구간은 관객에 의한 가림으로 관절 위치가 불안정했다. 분류 결과가 맞더라도 골격 움직임의 품질까지 보장하는 것은 아니다.
- 다음 단계에서는 유사 안무 구간과 촬영 환경을 다양화하고, visibility 기반 누락 보간·동작 속도 특징·시간적 모델과 접지 보정을 독립적으로 비교할 수 있다.

## 8. 원본 영상 출처

[video_sources.csv](video_sources.csv)의 35개 YouTube 링크를 참고한다. 영상 및 음악의 권리는 각 권리자에게 있으며, 이 프로젝트는 안무 분류 학습을 위한 교육용 실험이다. 원본 영상과 음원은 이 저장소에 포함하지 않는다.
