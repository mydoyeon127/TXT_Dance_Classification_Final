# TXT Dance Classification

**3D 관절 좌표를 활용한 투모로우바이투게더(TXT) 안무 7종 분류**

AI & Machine Learning 기말 프로젝트.
연준의 직캠에서 3D 관절 좌표를 추출하여 음악 없이 안무의
곡명을 분류한다. 최종 Baseline 모델의 평가 결과와
Viser 기반 3D 골격 시각화를 제공한다.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mydoyeon127/TXT_Dance_Classification_Final/blob/main/TXT_Dance_Demo.ipynb)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/mydoyeon127/TXT_Dance_Classification_Final?quickstart=1)

| 최종 테스트 지표 | 결과 |
| --- | ---: |
| 영상 단위 정확도 | **92.86% (13/14)** |
| 시퀀스 정확도 | 81.33% (122/150) |
| Macro F1 | 0.92 |

## 온라인 실행

### Google Colab

저장된 Baseline 모델의 테스트 성능과 실험 결과를 재현한다.
별도의 모델 재학습은 진행하지 않는다.

### GitHub Codespaces

GitHub Codespaces에서 별도의 로컬 개발 환경 없이
3D 안무 시각화와 분류 결과를 확인할 수 있다.

1. Open in GitHub Codespaces 버튼을 클릭한다.
2. Codespace를 생성하거나 기존 환경을 재개한다.
3. 자동 환경 설치 및 Viser 서버 실행을 기다린다.
4. 화면이 자동으로 열리지 않으면 PORTS 탭의 8080 포트를 연다.

최초 환경 구성에는 수 분이 소요될 수 있다.
온라인 환경에서는 원본 MP4를 제공하지 않으므로
음악 없이 시각화된다.

Chrome 또는 Microsoft Edge 등 WebGL을 지원하는 브라우저를 권장한다.
화면이 표시되지 않을 경우 그래픽 가속 설정을 확인한다.

자동 실행에 실패할 경우 터미널에서 다음 명령을 실행한다.

```bash
python scripts/p4_demo_music.py
```

## 1. 빠른 실행

### 실행 환경 및 설치

최종 프로젝트는 Windows, Python 3.9.12 환경에서 실행했다. Python 3.9 환경을 활성화한 뒤 저장소의 최상위 폴더에서 아래 명령을 실행한다.

```bash
git clone https://github.com/mydoyeon127/TXT_Dance_Classification_Final.git
cd TXT_Dance_Classification_Final
python --version
python -m pip install -r requirements.txt
```

이미 저장소를 다운로드했다면 `git clone`은 생략하고 해당 폴더에서 실행한다.

주요 라이브러리: PyTorch 2.8.0, NumPy 1.26.4, pandas 2.3.3, MediaPipe 0.10.21, SciPy 1.13.1, scikit-learn 1.6.1, Matplotlib 3.9.4, Viser 1.1.1. 전체 버전은 [requirements.txt](requirements.txt)에 명시했다.

### 최종 테스트 평가 및 그래프

저장된 모델을 사용하므로 재학습하지 않아도 된다.

```bash
python scripts/p4_evaluate_test.py
python scripts/p5_plot_results.py
```

첫 번째 명령은 `checkpoints/best_mlp_baseline.pth`를 불러와 테스트 예측과 혼동 행렬을 생성한다. 두 번째 명령은 저장된 학습 이력으로 4개 모델의 비교 그래프를 생성한다. 결과는 `data/output/`에 저장된다.

### 3D 시각화 실행 (Viser)

```bash
python scripts/p4_demo.py
```

터미널에 표시된 Viser의 실제 HTTP 주소를 브라우저에서 열면 된다. Test 또는 Validation, 곡명 및 A/B 안무 구간을 선택할 수 있으며, 전체 재생 버튼으로 각 클립을 순차 재생할 수 있다.

- 왼쪽: 관절 보정 전 골격
- 오른쪽: 시각화용 팔 관절 보정 골격
- 실제 곡명, 예측 곡명, 정오분류, 확신도 표시
- 종료: 터미널에서 `Ctrl+C`

최종 시연 버전은 음악 동기화 및 자동 접지 정렬 기능을 포함한다.
원본 MP4가 없는 경우에도 음악 없이 시각화를 실행할 수 있다.

```bash
python scripts/p4_demo_music.py
```

음원은 로컬 PC의 오디오 장치에서 재생된다. 음악과 동작을 함께 재생하려면 원본 클립 MP4를 `data/raw_videos/<label>/<label>_05_A.mp4`와 같은 기존 폴더 및 파일명 규칙에 맞춰 별도로 준비한다. 원본이 없으면 무음 데모를 사용하면 된다. 음악은 분류 모델 입력이 아니다.

## 2. 데이터셋 및 전처리

연준의 춤선을 기준으로 동일 인물의 서로 다른 곡을 구분하고자 했다. 각 곡에 대응하는 직캠 5개, 총 35개 원본에서 A/B 안무 구간을 선정해 70개 클립을 구성했다. 각 곡의 특징적인 동작과 다른 곡에서도 나타나는 유사 동작을 포함했다.

| ID | 곡명 | 라벨 |
|---:|---|---|
| 0 | Blue Hour (553) | `blue_hour` |
| 1 | Crown | `crown` |
| 2 | Love Language | `love_language` |
| 3 | Over The Moon | `over_the_moon` |
| 4 | Run Away (943) | `run_away` |
| 5 | Stick With You | `stick_with_you` |
| 6 | Sugar Rush Ride | `sugar_rush_ride` |

| 분할 | 원본 번호 | 원본 수 | 클립 수 | 시퀀스 수 |
|---|---|---:|---:|---:|
| Train | 01–03 | 21 | 42 | 455 |
| Validation | 04 | 7 | 14 | 154 |
| Test | 05 | 7 | 14 | 150 |
| 합계 | 01–05 | 35 | 70 | 759 |

동일한 원본 직캠의 A/B 구간은 동일 분할에 배정했다. 중첩 윈도우가 학습과 검증에 동시에 포함되지 않도록 원본 그룹 단위로 분할했다. Test는 학습 및 모델 선택에 사용하지 않았다. 정답 라벨은 유사 자세가 나타나는 경우에도 원본 영상의 곡명을 따른다.

**처리 과정**

1. MediaPipe Pose world landmarks로 33개 관절의 XYZ 좌표를 추출한다 (최대 30 FPS).
2. 관절의 Y축을 표시 좌표계에 맞게 반전하고, 기본 랜드마크 스무딩을 사용한다.
3. 좌표 배열 `(T, 33, 3)`을 길이 30프레임, stride 15의 윈도우로 구성한다.
4. 프레임별 99개 특징을 사용해 모델 입력 `(N, 30, 99)`을 생성한다.
5. visibility는 품질 분석에 사용하며 모델 입력에는 포함하지 않는다.

초기 추출에서 일부 Crown 클립의 디코딩이 조기에 중단되었고 Stick With You 05 B는 24프레임만 검출되었다. 문제 영상 6개를 Premiere Pro에서 다시 편집한 후 재추출하여 모두 30프레임 이상 확보했다.

원본 영상의 링크 및 데이터 분할은 [video_sources.csv](video_sources.csv)에 정리했다.

## 3. 모델 구조 및 학습 설정

Baseline은 수업에서 제공한 MLP 구조를 사용한다.

```text
Input (30, 99)
    ↓ Flatten (2,970)
Linear (2,970 → 128) + ReLU
    ↓
Linear (128 → 64) + ReLU
    ↓
Linear (64 → 7) → logits
```

| 항목 | 설정 |
|---|---|
| 손실 함수 | CrossEntropyLoss |
| 최적화 | Adam |
| Learning rate | 0.001 |
| Batch size | 16 |
| Epochs | 30 |
| Random seed | 42 (NumPy, PyTorch) |
| Checkpoint | 검증 시퀀스 정확도가 처음 최고값에 도달한 epoch |
| 영상 단위 예측 | 같은 클립의 시퀀스별 softmax 확률을 평균한 뒤 argmax |

## 4. 비교 실험 및 결과

세 가지 개선 실험은 Baseline을 기준으로 각각 별도의 요소를 변경하여 비교했다.

| 모델 | 변경 요소 | 저장 epoch | 검증 시퀀스 정확도 | 검증 영상 정확도 |
|---|---|---:|---:|---:|
| **Baseline** | 추가 Gaussian 없음 | 24 | 75.32% | **92.86% (13/14)** |
| Smoothing | 시간축 Gaussian σ=1.5 | 26 | 76.62% | 85.71% (12/14) |
| Class Weight | 클래스별 가중 CrossEntropy | 25 | 75.97% | 85.71% (12/14) |
| Dropout | 두 은닉층의 Dropout p=0.3 | 26 | 76.62% | 85.71% (12/14) |

- **Smoothing:** 관절 떨림을 줄이기 위해 도입했으나 검증 영상 정확도가 하락했다. 빠르고 세밀한 안무의 구별 단서까지 약해졌을 가능성이 있다.
- **Class Weight:** 클래스별 시퀀스 수의 차이를 보완하고자 가중치를 적용했다. 시퀀스 정확도는 소폭 상승했지만 영상 정확도는 개선되지 않았다.
- **Dropout:** 학습·검증 성능 격차를 줄이기 위해 적용했다. 손실 격차는 줄었으나 영상 단위 분류 성능은 하락했다.

최종 목표는 영상 전체의 곡명 분류이므로 검증 영상 정확도가 가장 높았던 Baseline을 최종 모델로 선택했다. 시각화에서는 팔 관절의 화면용 Median(3) + Gaussian(σ=0.6) 보정과 자동 접지 정렬을 적용한다. 화면 보정과 음원은 모델 추론 및 평가 결과를 변경하지 않는다.

### 최종 Test 결과

| 실제 곡명 | 정분류 영상 수 |
|---|---:|
| Blue Hour | 2/2 |
| Crown | 2/2 |
| Love Language | 1/2 |
| Over The Moon | 2/2 |
| Run Away | 2/2 |
| Stick With You | 2/2 |
| Sugar Rush Ride | 2/2 |
| **합계** | **13/14** |

결과 파일: `data/output/test_baseline_results.csv`, `test_baseline_summary.csv`, `test_classification_report.csv`, `test_failed_cases.csv`, `test_confusion_matrix.png`.

학습 비교 파일: `training_loss_4models.png`, `training_accuracy_4models.png`, `validation_model_comparison.png`, `validation_model_summary.csv`.

## 5. 실패 분석과 향후 개선

- **Love Language 05_A:** Over The Moon으로 오분류(평균 softmax 확률 30.74%). 두 곡의 상체 앞쪽 팔 동작과 팔을 뻗는 자세가 유사하다. MLP가 관절 속도나 동작의 전환 관계를 명시적으로 모델링하지 않는 점이 혼동에 영향을 주었을 가능성이 있다.
- **Crown 05_A:** 영상은 정분류했지만 앉았다 일어나는 구간의 관객 가림과 관절 위치 불안정성이 관찰되었다. 자동 접지 정렬은 골격 전체 높이를 조정하는 방식이며 잘못 검출된 관절을 직접 복원하지 못한다.
- **후속 과제:** 유사 안무 데이터 확대, 낮은 visibility 구간의 보간, 관절 길이 제약, 속도 특징 및 시간적 모델을 별도 검증 데이터에서 비교한다.
- - **실험 한계:** 동일 수행자를 대상으로 단일 seed(42)를 사용했으며, 검증 클립 14개와 테스트 클립 14개를 각각 평가했다. 다른 수행자 및 촬영 환경에서의 일반화 성능과 다중 seed에 대한 성능 변동은 검증하지 않았다.

## 6. 학습 과정 재현 (선택)

> 기존 체크포인트와 학습 이력에 같은 이름으로 저장하므로 재학습 전 백업하거나 별도의 저장소 복사본에서 실행한다. 최종 제출 수치를 확인하려면 1절의 저장 모델 평가를 우선한다.

공개된 키포인트에서 데이터셋 생성 후 학습을 진행한다.

```bash
python scripts/p2_create_dataset.py
python scripts/p2_create_dataset_smooth.py
python scripts/p3_train_mlp.py
python scripts/p3_train_mlp_smooth.py
python scripts/p3_train_mlp_weighted.py
python scripts/p3_train_mlp_dropout.py
python scripts/p4_evaluate_test.py
python scripts/p5_plot_results.py
```

영상 예측 비교가 필요한 경우 `python scripts/p4_compare_validation.py`를 실행하고 Viser를 종료한 뒤 `python scripts/p4_compare_weighted.py`를 실행한다. Dropout 비교는 저장 체크포인트 시점의 검증 학습 이력을 사용한다.

원본 MP4를 별도로 확보한 경우 `python scripts/p1_create_raw_keypoints.py`로 관절 추출을 수행할 수 있다. `p1_retry_keypoints.py`는 초기 문제 클립 재추출 기록에 해당한다. `p1_2_post_processing.py`는 초기 Unity 호환 후처리 예제이며 최종 MLP 실행 경로에는 사용하지 않는다. 원본의 편집 구간 및 설정이 모두 제공되지는 않으므로 함께 제공된 키포인트로 재현하는 것을 권장한다.

## 7. 저장소 구조

```text
TXT_Dance_Classification_Final/
├── .devcontainer/
│   └── devcontainer.json        # Codespaces 자동 실행 설정
├── README.md
├── TXT_Dance_Demo.ipynb          # Colab 성능 재현
├── requirements.txt
├── video_sources.csv
├── .gitignore
├── checkpoints/                 # 4개 학습 모델의 저장 가중치
├── scripts/
│   ├── p1_create_raw_keypoints.py
│   ├── p1_retry_keypoints.py
│   ├── p1_2_post_processing.py
│   ├── p2_create_dataset.py
│   ├── p2_create_dataset_smooth.py
│   ├── p3_train_mlp*.py
│   ├── p4_evaluate_test.py
│   ├── p4_compare_*.py
│   ├── p4_predict.py
│   ├── p4_demo.py
│   ├── p4_demo_music.py
│   └── p5_plot_results.py
├── utils/                       # 골격 시각화 도구
└── data/
    ├── raw_keypoints/            # 추출된 NPZ 키포인트
    ├── dataset/                  # Baseline용 시퀀스 및 라벨
    ├── dataset_smooth/           # Smoothing 실험용 시퀀스
    └── output/                   # 추출 보고서, 학습 이력, 평가 결과
```

## 8. 원본 출처 및 공개 범위

35개 YouTube 직캠의 원본 링크는 [video_sources.csv](video_sources.csv)에 정리했다. 영상과 음악의 권리는 각 권리자에게 있으며 이 프로젝트는 교육용 안무 분류 실험이다. 원본 영상, 음원 및 제출용 데모 MP4는 공개 저장소에 포함하지 않는다. 데모 MP4와 기술 보고서 PDF는 E-class에 별도로 제출한다.
