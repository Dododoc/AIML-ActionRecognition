"""
Experiment table of the final project.

Every experiment = its parent's settings + ONE change, and records the four items the Final Guide
(p.8) requires: diagnosis (problem found in the previous result), change, result (written by the
runner to results/experiments/<ID>.json) and interpretation/next (filled in after the run).
"""

BASE = dict(
    prep="raw",          # keypoints -> clips: 'raw' (provided p2) or 'ours' (Assignment 3 post-processing)
    seq_len=30, stride=15,
    min_speed=0.0,       # label rule: drop windows whose mean body-joint speed (m/s) is below this
    align="none",        # per-window alignment before the features: 'none' or 'facing'
    feat="xyz",         # per-frame input features
    model="mlp",         # provided ActionMLP (Flatten -> 128 -> 64 -> classes) or 'cnn' (utils/exp_models.py)
    aug=[],              # training-only augmentation: 'mirror', 'fast' (x1.25), 'slow' (x0.8)
    epochs=30, lr=1e-3, batch=16,
    folds=5, seeds=[42, 43, 44],
)

EXPERIMENTS = {
    "B0": dict(
        parent=None, set={},
        diagnosis="-",
        change="베이스라인: 제공 코드 그대로 (p2 윈도우 30프레임·stride 15·99차원, p3 ActionMLP). num_classes만 4로 수정",
        interpretation="학습 99.6% vs 검증 68.1%: 학습 영상은 외우지만 새 영상에 일반화 못 함. 오답이 특정 영상에 몰림 "
                       "(8w_iOpqjqNI 19%, 2PIPADMFYCA 20%). 큐레이션 밖 윈도우 정확도(66.5%)와 안쪽(68.4%)이 비슷해 "
                       "구간 문제는 아님. 몸 방향(골반 축 각도)별로 보면 다수 방향(yaw≥0, 65%) 74.6% vs 반대 방향 56.1% "
                       "→ 다음: 카메라 기준 좌표 때문에 같은 동작이 방향에 따라 다른 숫자로 보이는지 확인 (E1)",
    ),
    "E1": dict(
        parent="B0", set=dict(align="facing"),
        diagnosis="B0의 정확도가 몸이 향한 방향에 따라 56~75%로 갈림. 입력이 카메라 기준 좌표라 같은 동작도 "
                  "촬영 방향이 다르면 다른 숫자가 됨. 학습 영상에 드문 방향의 영상이 통째로 틀림",
        change="윈도우마다 골반 좌우 축이 +x를 향하도록 수직축 회전 (몸 방향 정규화)",
        interpretation="68.1 → 70.2 ± 2.7% (seed별 69.1 / 74.0 / 67.6): 평균 +2.1%p이지만 seed 편차 안이라 전체 정확도로는 "
                       "개선을 확정할 수 없음. 겨냥한 부분은 개선: Lunge F1 0.61 → 0.71, Lunge→JumpSquat 18 → 9%, "
                       "방향 때문에 통째로 틀리던 Lunge 영상 8w_iOpqjqNI 19 → 79%. 정면 쪽(−60°~60°) 윈도우 "
                       "49.9→57.3, 66.9→72.5, 80.9→83.2. 옆모습(|각도|>60°)은 그대로(52.0→48.5, 75.9→75.3)이고 "
                       "JumpSquat→Squat은 18 → 25%로 늘어남. 옆모습에서 방향 추정이 흔들린다는 가설은 기각(윈도우 내 "
                       "흔들림 정면 4.6° vs 옆 6.0°). 남은 혼동: JumpingJack→Lunge 22%, JumpSquat→Squat 25%. 틀린 클립을 "
                       "다시 보니 JumpingJack 영상(iSSAk4XCsRA, 19%)의 오답 대부분이 손을 허리에 얹고 서 있는 구간 "
                       "→ 다음: 정지 구간 라벨 문제 (E2)",
    ),
    "E2": dict(
        parent="E1", set=dict(min_speed=0.1),
        diagnosis="E1 오답을 다시 보니 운동 사이 서 있는 구간·자세 유지 구간에도 운동 라벨이 붙어 있음. 몸 관절 평균 "
                  "속도 0.1 m/s 미만 윈도우가 93개(10%)이고 정확도 43.7% (나머지 73.3%). 이 구간은 4개 운동 중 어느 "
                  "것도 아니므로 맞힐 수 없는 라벨",
        change="라벨 규칙 추가: 몸 관절 평균 속도 0.1 m/s 미만 윈도우는 '정지'로 보고 학습·평가에서 제외 "
               "(기준값은 속도 분포의 하위 10%이고, 기준 위·아래 윈도우를 영상으로 확인함). 비교는 모든 실험을 같은 "
               "'움직이는 윈도우' 집합에서 측정",
        interpretation="같은 812개 움직이는 윈도우에서 73.3 → 75.0 ± 1.4% (macro-F1 0.730 → 0.745). 전체 차이 +1.7%p는 "
                       "작지만, 겨냥한 혼동이 줄어듦: JumpingJack→Lunge 22 → 13%, JumpingJack 정답률 70 → 84%, "
                       "JumpingJack F1 +0.07, Lunge F1 +0.07. 다른 클래스는 나빠지지 않음. 남은 가장 큰 혼동은 "
                       "JumpSquat→Squat 22%, Squat→JumpSquat 17%. 틀린 JumpSquat 영상(dkS9j0GJw5E, 12%)을 다시 보면 "
                       "앉는 자세는 Squat과 같고 차이는 공중에 뜨는 순간뿐인데, 입력이 골반 중심 좌표라 몸 전체가 "
                       "뜨는 정보가 없음 → 다음: 몸 높이 복원 (E3)",
    ),
    "E3": dict(
        parent="E2", set=dict(prep="ours"),
        diagnosis="JumpSquat→Squat 22%. 두 동작의 차이는 '몸 전체가 바닥에서 뜨는가'인데 MediaPipe world 좌표는 "
                  "매 프레임 골반을 원점에 두므로 이 정보가 지워짐. 과제 3에서 피처 1개(발 최저 높이)로 Squat vs "
                  "JumpSquat을 나눴을 때 raw 46% vs 과제 3 후처리 85% (균형 정확도)",
        change="입력을 과제 3 후처리 결과로 교체 (접촉 기반 루트 복원으로 바닥 기준 몸 높이 포함, 30 fps 통일)",
        interpretation="76.0 ± 4.5%. 대조 실험 E3c(같은 695개 윈도우, 높이만 제거) 71.8% 대비 +4.2%p, JumpSquat F1 "
                       "0.63 → 0.71, JumpSquat→Squat −8.7%p → 높이 정보가 원인이었음을 확인. 그러나 E2(75.0%)와의 "
                       "차이 +1.0%p는 seed 편차(±4.5) 안이고, E3c(71.8%)는 E2보다 낮음: 후처리 과정에서 다른 무언가가 "
                       "성능을 깎음. 차이 중 하나는 "
                       "윈도우가 담는 시간: 원본 대부분이 24 fps라 30프레임 = 1.25 s였는데 30 fps 통일로 1.0 s가 됨. "
                       "골반(점핑잭은 손목) 높이로 반복 주기를 재 보니 중앙값 JumpingJack 0.97 s, JumpSquat 1.40 s, "
                       "Lunge 3.25 s, Squat 4.07 s, 반복의 68%가 1 s보다 김 → 다음: 윈도우가 반복 1회를 담도록 (E4)",
    ),
    "E3c": dict(
        parent="E2", set=dict(prep="ours_local"),
        diagnosis="E3는 노이즈 제거·30 fps 통일·높이 복원이 한꺼번에 들어감. 개선이 '높이' 때문인지 확인 필요",
        change="대조 실험: E3와 같은 후처리지만 매 프레임 골반 중심으로 되돌림 (높이 정보만 제거)",
        interpretation="71.8 ± 3.9%. E3와 같은 윈도우에서 4.2%p 낮음, JumpSquat F1 0.63 (E3 0.71). 높이를 빼면 "
                       "JumpSquat→Squat 혼동이 되살아남 → E3의 개선은 노이즈 제거가 아니라 높이 정보 때문",
    ),
    "E4": dict(
        parent="E3", set=dict(seq_len=60),
        diagnosis="30프레임(1.0 s) 윈도우가 반복 1회보다 짧음. 반복 주기 중앙값 JumpSquat 1.40 s, Lunge 3.25 s, "
                  "Squat 4.07 s, 전체 반복의 68%가 1 s 초과 → 윈도우 대부분이 동작의 일부(예: 내려가는 중)만 봄",
        change="윈도우 길이 30 → 60프레임 (2.0 s). JumpSquat 반복의 89%, JumpingJack의 95%가 한 윈도우에 들어가고 "
               "중앙값 기준 Lunge 반복의 약 60%, Squat 반복의 약 절반을 담는 길이. stride 15는 그대로",
        interpretation="71.4 ± 3.0%로 E3(76.0%)보다 하락 → 가설을 그대로 받아들일 수 없음. MLP는 입력을 펼쳐 프레임 "
                       "위치마다 다른 가중치를 쓰므로, 같은 동작도 윈도우 안 시작 위치가 다르면 다른 입력이 됨. 길이를 "
                       "두 배로 하니 입력 5,940차원·파라미터 76.9만 개로 커지고 윈도우는 644개로 줄어 외우기만 심해짐 "
                       "(학습 99.3%). 강의(W14 p.22)의 'MLP는 시간 순서를 직접 다루지 않는다'가 실제로 드러남 → 다음: "
                       "시간축으로 같은 필터를 공유하는 모델 (E5)",
    ),
    "E5": dict(
        parent="E4", set=dict(model="cnn"),
        diagnosis="E4에서 긴 윈도우가 MLP에 오히려 해로웠음. MLP는 프레임 위치별 가중치라 동작의 시작 위치가 바뀌면 "
                  "다른 패턴으로 봄 + 입력이 길수록 파라미터가 늘어 과적합",
        change="모델 MLP → 1D-CNN (시간축 합성곱 3층, 커널 5프레임, 채널 64, 시간 평균 풀링, dropout 0.3). "
               "파라미터 76.9만 → 7.3만 개, 윈도우 길이와 무관",
        interpretation="E4와 같은 644개 윈도우에서 71.4 → 80.3% (macro-F1 0.716 → 0.805). Lunge F1 0.64 → 0.83, "
                       "Lunge→Squat −16.1%p. 대조 실험 E5c(같은 CNN, 30프레임) 73.0% → CNN에서는 긴 윈도우가 +7.3%p: "
                       "E4의 가설(윈도우가 반복을 자름)은 맞았고, MLP가 그것을 활용하지 못했던 것. 그러나 seed별 "
                       "85.6 / 70.2 / 85.1%로 편차가 큼(±7.1). fold별로 보면 같은 영상이 seed에 따라 0%↔100%로 뒤집힘 "
                       "(iiKn5FiVUjI 0/0/100, TQfhY5oJ_Sc 89/0/83). fold마다 학습 영상이 약 26개(클래스당 6~7개)뿐이라 "
                       "판단이 몇몇 학습 영상에 크게 좌우됨 → 다음: 영상 간에 실제로 다른 요소(좌우, 속도)를 늘린 데이터 증강 (E6)",
    ),
    "E5c": dict(
        parent="E5", set=dict(seq_len=30),
        diagnosis="E5에서 좋아졌다면 그것이 모델 덕인지, 모델이 긴 윈도우를 쓸 수 있게 된 덕인지 구분 필요",
        change="대조 실험: E5와 같은 1D-CNN을 30프레임(1.0 s) 윈도우로",
        interpretation="73.0 ± 2.1%. E5(60프레임) 80.3%보다 7.3%p 낮음 → 개선의 상당 부분은 CNN이 긴 윈도우를 "
                       "쓸 수 있게 된 덕분. 30프레임끼리 비교하면 MLP(E3) 76.0% vs CNN 73.0%로 짧은 윈도우에서는 CNN의 "
                       "이점이 없음",
    ),
    "E6": dict(
        parent="E5", set=dict(aug=["mirror", "fast", "slow"]),
        diagnosis="E5의 seed 편차 ±7.1%p. 같은 영상이 학습 영상 조합에 따라 0%↔100%로 뒤집힘. 학습 영상이 fold당 "
                  "약 26개뿐이라 좌우(어느 다리로 런지하는지, 어느 쪽을 보는지)와 반복 속도(JumpSquat 주기 사분위 "
                  "1.2~1.7 s)의 다양성이 부족",
        change="학습 fold에만 데이터 증강 추가: 좌우 반전(x → −x, 좌우 관절 교환), 재생 속도 ×1.25, ×0.8. "
               "학습 윈도우 약 4배. 평가는 원본 윈도우만",
        interpretation="83.1 ± 1.8% (macro-F1 0.830). seed 편차 ±7.1 → ±1.8로 진단한 불안정이 줄어듦 "
                       "(seed별 84.5 / 80.6 / 84.2). JumpSquat F1 +0.05, Lunge F1 +0.07(0.90), Squat −0.01. "
                       "뒤집히던 영상 안정화(iiKn5FiVUjI 33→100%, BRfxI2Es2lE 67→100%). 남은 가장 큰 혼동 "
                       "Squat→JumpSquat 16%, JumpSquat→Squat 21%. 윈도우 안 발 높이 최댓값별로 보면 20 cm 이상 뛴 "
                       "JumpSquat은 98.6% 정답, 10 cm 미만은 10~23%: 낮게 뛰는 영상(flBodwEKe30 9.9 cm, "
                       "dkS9j0GJw5E 11.3 cm)이 틀림. 틀린 58개 윈도우에서 골반의 최대 상승 속도는 정답 쪽을 가리킴"
                       "(JumpSquat→Squat 오답 1.05 m/s, Squat→JumpSquat 오답 0.37 m/s, 기준 0.85 m/s 규칙이 오답의 "
                       "69%에서 정답) → 다음: 속도를 입력에 명시 (E7)",
    ),
    "E7": dict(
        parent="E6", set=dict(feat="xyz_vel"),
        diagnosis="Squat↔JumpSquat 오답은 점프가 낮아(10 cm 미만) 높이로는 애매한 윈도우. 이 오답에서 골반의 "
                  "최대 상승 속도는 정답을 가리키지만(69%), 프레임 간 위치 변화는 평균 1.2 cm로 좌표 범위 2.24 m의 "
                  "0.5%에 불과해 입력 속에 묻혀 있음",
        change="입력 피처: 관절 위치 99 → 위치 99 + 속도 99 (m/s, 프레임 차분 × 30) = 198차원",
        interpretation="87.8 ± 1.1% (macro-F1 0.878, seed별 87.6 / 86.6 / 89.3). 모든 클래스 F1 상승(Squat +0.03, "
                       "JumpSquat +0.03, JumpingJack +0.09, Lunge +0.04). Squat→JumpSquat 16 → 7%: 가짜 점프로 "
                       "틀리던 Squat 영상 hOzIP_sDfU0 22 → 78%. 그러나 겨냥한 JumpSquat→Squat은 21 → 26%로 오히려 "
                       "늘어남: 낮게 뛰는 두 영상(dkS9j0GJw5E 11.3 cm 18.5%, flBodwEKe30 9.9 cm 0%)이 그대로 틀리고, "
                       "발 높이 10 cm 미만 JumpSquat 윈도우 정답률 12% (n=25). → 최종 모델로 채택. 남은 실패(낮은 점프)는 "
                       "분석 절에서 해결하지 못한 실패로 다룸",
    ),
}

# Analyses that change how results are presented, not the trained model (no retraining).
NOTES = {
    "E8": dict(
        diagnosis="데모는 시간에 따라 라벨을 보여 줘야 함 (Final Guide p.2: 예측 표현 단위는 자유, 이유를 보고서에). "
                  "E7 윈도우 단위 예측에서 같은 클립의 연속 윈도우끼리 라벨이 바뀌는 비율 4.5%",
        change="예측 표현 단위: 윈도우(2 s) → 인접 3개 윈도우 확률 평균(약 3 s). 비교: 5·7개, 클립 전체 "
               "(scripts/e6_prediction_unit.py, 재학습 없음)",
        interpretation="3개: 88.3%·라벨 변경 2.8%, 5개: 89.1%·1.8%, 7개: 89.2%·1.0%, 클립 전체 90.5%. 3개를 선택: "
                       "깜빡임을 거의 절반으로 줄이면서 동작이 바뀌는 순간을 1 s 정도만 늦춤. 5개 이상은 정확도 이득이 "
                       "0.8%p뿐인데 전환 구간이 4~5 s 흐려짐. 클립 전체 평균은 한 영상에 한 동작만 있을 때만 쓸 수 있어 "
                       "데모에는 부적합",
    ),
}


def config(exp_id):
    e = EXPERIMENTS[exp_id]
    cfg = dict(BASE) if e["parent"] is None else config(e["parent"])
    cfg.update(e["set"])
    return cfg
