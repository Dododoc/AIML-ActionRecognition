# 3D 키포인트 기반 운동 동작 인식 · AI/ML Final Project · 김건 20225650

영상 → MediaPipe 3D 키포인트(33개 관절) → PyTorch 분류기로 **Squat · JumpSquat · JumpingJack · Lunge** 4개 운동을 구분합니다.

- 학습: YouTube 영상 33개 (출처 `data/video_list.txt`), 테스트: 직접 촬영한 영상 21개 (`data/test_list.txt`)
- 레포에는 **키포인트 파일만** 있고 영상은 없습니다 (과목 규칙). 아래 명령은 모두 영상 없이 실행됩니다.
- 보고서의 모든 숫자는 `results/` 의 JSON과 `docs/EXPERIMENT_LOG.md`, `docs/TEST_RESULTS.md` 에서 나옵니다.

## 1. 환경

Python **3.10** (3.10.21, Windows 11, CPU에서 확인. GPU 불필요)

```bash
pip install -r requirements.txt
```

## 2. 학습

```bash
python scripts/e4_train_final.py E7     # 최종 모델 -> checkpoints/E7.pth  (CPU 약 1분 30초)
python scripts/e4_train_final.py B0     # 제공 베이스라인 MLP -> checkpoints/B0.pth
```

학습된 두 모델은 `checkpoints/` 에 들어 있어서, 학습을 건너뛰고 3번으로 가도 됩니다.
설정은 `scripts/experiments.py` 한 곳에 있습니다 (E7 = 최종 설정, B0 = 제공 코드 그대로).

## 3. 데모

```bash
python app.py                           # http://127.0.0.1:7860 : 영상을 올리면 분석 결과를 보여 줌
python scripts/e5_test_eval.py B0 E7    # 직접 촬영한 테스트 영상 21개의 키포인트로 두 모델 평가
```

`app.py` 는 올린 영상에서 키포인트를 뽑아 후처리하고, 프레임마다 예측 라벨·확신도·4개 클래스 확률을 영상 위에
그려 줍니다. 판정 요약(최종 라벨, 평균 확신도, 반복 횟수 추정, 판정한 시간 비율)과 시간별 확률 그래프도 나옵니다.
몸 전체가 안 보이거나 가만히 서 있는 구간은 "판정 안 함"으로 표시합니다.

제출한 데모 영상(E-class)은 같은 그리기 코드로 테스트 영상에 예측을 입힌 것입니다
(`scripts/e7_video_predictions.py test-video E7 --all` → `scripts/e9_make_demo.py`, 원본 영상이 필요해서 레포만으로는 실행되지 않음).

## 4. 결과 요약

| | 제공 베이스라인 (B0) | 최종 모델 (E7) |
|---|---|---|
| 입력 텐서 | (30, 99): 30프레임 × 33관절 xyz | (60, 198): 2초 × (위치 99 + 속도 99) |
| 모델 | MLP 2970→128→64→4, 파라미터 388,804개 | 1D CNN (Conv1d k=5, 64채널 × 3 → 시간 평균 → Linear), 105,156개 |
| 교차검증 정확도 (영상 단위 5-fold × seed 3개) | 68.1 ± 0.8% | **87.8 ± 1.1%** |
| 교차검증 macro-F1 | 0.683 | **0.878** |
| **테스트** 윈도우 정확도 (직접 촬영, 1회 평가) | 68.9% (447개) | **85.1%** (289개) |
| 테스트 macro-F1 | 0.656 | **0.827** |
| 테스트: 두 모델이 모두 판정한 프레임에서의 정확도 | 76.3% | **85.3%** |
| 테스트: 판정한 시간 / 영상 | 243.5 s 중 238.6 s / 21개 | 243.5 s 중 186.0 s / 19개 |
| 테스트: 영상 단위 정확도 (판정 안 함 = 오답) | 15/21 | 15/21 |

- 테스트 영상이 21개뿐이라 불확실성이 큽니다. 영상 단위 부트스트랩 95% 구간: E7 68~98%, 같은 프레임에서 E7 − B0 = +3.3 ~ +16.6%p.
- E7은 몸 전체가 보이고 움직이는 구간만 판정합니다. 그래서 2개 영상(발이 화면 밖으로 나간 영상, 뒤꿈치가 가려진 영상)은 판정하지 못했고,
  영상 단위 정확도는 베이스라인과 같습니다.
- 남은 가장 큰 실패: **낮게 뛴 JumpSquat을 Squat으로 판정** (발이 10 cm 미만으로 뜬 윈도우 정답률 8%, 20 cm 이상 100%),
  **옆에서 찍은 JumpingJack을 Lunge로 판정** (학습 윈도우 중 옆모습 비율: JumpingJack 9.6%, Lunge 58.6%).
- 혼동 행렬: `results/test/E7.png`, 실패 분석 그림: `results/test/analysis.png`, 시간별 예측: `results/test/E7_timeline_test.png`

- 분할은 영상 단위입니다. 같은 베이스라인을 윈도우 단위로 섞어 나누면 94.1%, 영상 단위로는 68.1%가 나옵니다 (`scripts/e0_split_check.py`).

실험 과정(진단 → 변경 1개 → 결과 → 해석)은 `docs/EXPERIMENT_LOG.md`, 테스트 결과와 실패 분석은 `docs/TEST_RESULTS.md` 에 있습니다.

| 실험 | 바꾼 것 1개 | 교차검증 정확도 |
|---|---|---|
| B0 | 제공 코드 그대로 | 68.1 ± 0.8 |
| E1 | 몸이 향한 방향을 맞춤 (수직축 회전) | 70.2 ± 2.7 |
| E2 | 가만히 서 있는 윈도우를 라벨에서 제외 | 75.0 ± 1.4 |
| E3 | 과제 3 후처리 (바닥 기준 몸 높이 복원) | 76.0 ± 4.5 |
| E4 | 윈도우 1초 → 2초 | 71.4 ± 3.0 |
| E5 | MLP → 1D CNN | 80.3 ± 7.1 |
| E6 | 학습 fold에만 증강 (좌우 반전, 빠르게, 느리게) | 83.1 ± 1.8 |
| E7 | 입력에 관절 속도 추가 | **87.8 ± 1.1** |

(E3c, E5c는 대조 실험, E8은 예측을 보여 주는 단위 분석. E2부터 평가 윈도우 집합이 달라지므로 같은 집합에서의 비교는 실험 기록 참고)

## 5. 전체 재실행 순서

```bash
# (영상이 있을 때만) 영상 -> 키포인트. 레포에는 이 단계의 결과가 들어 있음
python scripts/p1_create_raw_keypoints.py           # data/raw_videos/<Class>/*.mp4      -> data/raw_keypoints/
python scripts/p1_create_raw_keypoints.py --test    # data/raw_videos_test/<Class>/*.mp4 -> data/test_keypoints/

# 키포인트부터 보고서의 모든 숫자·표·그림까지 (CPU 약 1시간 10분)
bash run_all.sh
```

`run_all.sh` 가 실행하는 순서:

| 순서 | 스크립트 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `scripts/e1_run_experiment.py --all` | 실험 표의 모든 행을 교차검증 | `results/experiments/<ID>.json`, `.png` |
| 2 | `scripts/e2_diagnose.py A B` | 두 실험 비교 (겨냥한 혼동이 줄었는지) | `compare_<A>_<B>.json` |
| 3 | `scripts/e6_prediction_unit.py E7` | 예측 단위 분석 (E8) | `E8_prediction_unit.json` |
| 4 | `scripts/e3_experiment_table.py` | 실험 기록 문서 생성 | `docs/EXPERIMENT_LOG.md` |
| 5 | `scripts/e4_train_final.py B0`, `E7` | 전체 학습 영상으로 최종 학습 | `checkpoints/<ID>.pth` |
| 6 | `scripts/e5_test_eval.py B0 E7` | 테스트 평가 | `results/test/<ID>.json`, `.png` |
| 7 | `scripts/e8_test_analysis.py` | 실패 분석, 신뢰구간 | `results/test/analysis.json`, `.png` |
| 8 | `scripts/e0_split_check.py`, `scripts/r1_report_figures.py` | 영상 단위 분할의 근거, 보고서 그림 | `split_check.json`, `results/report/*.png` |

같은 코드에서는 결과가 소수점까지 재현됩니다 (seed 고정, CPU). 후처리(`utils/motion_pp.py`)는 데이터를 읽을 때 자동으로
적용되고 `data/cache/` 에 저장됩니다.

제공 코드 경로도 그대로 실행됩니다: `p1_2_post_processing.py` → `p2_create_dataset.py` → `p3_train_mlp.py` → `p4_predict.py`
(베이스라인 B0는 이 p2의 윈도우 설정과 p3의 `ActionMLP` 를 그대로 가져다 씁니다).

## 데이터

| | 학습·검증 | 테스트 |
|---|---|---|
| 출처 | YouTube 33개 (`data/video_list.txt`) | 직접 촬영 21개 (`data/test_list.txt`) |
| 클래스별 영상 수 (Squat / JumpSquat / JumpingJack / Lunge) | 8 / 9 / 7 / 9 | 5 / 6 / 5 / 5 |
| 사람·장소 | 영상마다 다름 | 본인과 친구 1명, 방 1곳, 정면·45°·옆 |
| 키포인트 | `data/raw_keypoints/` | `data/test_keypoints/` |

테스트 영상은 학습·검증에 쓰지 않았고, 설정을 모두 정한 뒤 한 번만 평가했습니다. 학습 영상과 사람·장소·촬영 세션이
겹치지 않습니다. 한계: 테스트 장소가 한 곳입니다.

## 폴더

```
app.py                      데모 앱 (Gradio)
run_all.sh                  전체 재실행
scripts/experiments.py      실험 표: 실험마다 진단·변경·해석과 설정
scripts/e1 ~ e9             실험 실행, 비교, 최종 학습, 테스트 평가, 분석, 예측 영상
scripts/p1 ~ p4             제공 코드 (p1, p1_2는 과제 3에서 수정. 원본은 scripts/original/)
utils/exp_data.py           키포인트 -> 클립 -> 윈도우 -> 입력 (방향 정렬, 증강, 속도 피처)
utils/exp_core.py           교차검증·학습 공통 코드
utils/exp_models.py         ActionMLP(제공), TemporalCNN
utils/motion_pp.py          과제 3 후처리 (구간 선별, 좌우 교정, 평활, 바닥 기준 높이 복원)
checkpoints/                B0.pth, E7.pth
data/                       키포인트, 영상 목록
results/                    실험·테스트 결과 (JSON, 그림)
docs/                       실험 기록, 테스트 결과, 계획, 과제 3 README
report/                     보고서를 만드는 코드 (build_final_report.py). 보고서 PDF는 E-class에 제출
```

과제 3(3D 모션 후처리)의 설명은 `docs/ASSIGNMENT3.md`, 제출 시점의 코드는 태그 `assignment3` 입니다.
