"""
Build docs/EXPERIMENT_LOG.md from the experiment table (scripts/experiments.py) and the results
(results/experiments/<ID>.json). Every number in the report comes from this file.

    python scripts/e3_experiment_table.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Korean text and symbols in the Windows console
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from experiments import BASE, EXPERIMENTS, NOTES, config  # noqa: E402
from utils.exp_core import OUT_DIR  # noqa: E402
from utils.exp_data import CLASSES  # noqa: E402

OUT = os.path.join(ROOT, "docs", "EXPERIMENT_LOG.md")


def video_level(exp_id, common):
    """Accuracy when each video's window probabilities are averaged (same video set for every experiment)."""
    p = np.load(os.path.join(OUT_DIR, f"{exp_id}_pred.npz"))
    P, y, v = p["probs"], p["y"], p["video"]
    accs = []
    for s in range(len(P)):
        accs.append(np.mean([P[s][v == x].mean(0).argmax() == y[v == x][0] for x in common]))
    return float(np.mean(accs)), float(np.std(accs))


def common_videos():
    sets = [set(np.load(os.path.join(OUT_DIR, f"{e}_pred.npz"))["video"]) for e in EXPERIMENTS
            if os.path.exists(os.path.join(OUT_DIR, f"{e}_pred.npz"))]
    return sorted(set.intersection(*sets))


def diff(exp_id):
    e = EXPERIMENTS[exp_id]
    if e["parent"] is None:
        return "-"
    return ", ".join(f"{k}: {config(e['parent'])[k]} → {v}" for k, v in e["set"].items())


def main():
    lines = ["# 실험 기록 (자동 생성: scripts/e3_experiment_table.py)", "",
             "평가: 영상 단위 5-fold 교차검증 × seed 3개 (42, 43, 44), 30 epoch 고정, 검증 fold로 모델 선택 안 함.",
             "정확도·macro-F1은 seed 3개의 평균 ± 표준편차.", "",
             "읽는 법: seed를 바꾸면 fold 배정과 초기값이 함께 바뀌며, 표준편차는 대부분 1~4%p. 입력을 평균 0.6 mm 바꾸는 "
             "코드 수정만으로도 E2가 77.0 → 75.0%로 달라진 적이 있음(재실행으로 확인). 따라서 2%p 안팎의 차이는 그 자체로 "
             "근거로 삼지 않고, 겨냥한 혼동 칸·클래스 F1·대조 실험으로 판단함. 같은 코드에서는 결과가 소수점까지 재현됨 "
             "(B0, E3~E7 재실행 일치).", "",
             f"기본 설정: `{json.dumps(BASE, ensure_ascii=False)}`", "",
             "## 요약 표", "",
             "| ID | 바꾼 설정 | 윈도우 | 정확도 | macro-F1 | 영상 단위 정확도 | 학습 정확도 | "
             + " | ".join(f"F1 {c}" for c in CLASSES) + " |",
             "|---|---|---|---|---|---|---|" + "---|" * len(CLASSES)]
    common = common_videos()
    lines[5:5] = [f"'영상 단위 정확도'는 영상마다 윈도우 확률을 평균해 판정한 정확도로, 모든 실험에 공통인 "
                  f"{len(common)}개 영상에서 계산 (실험마다 윈도우 집합이 달라 윈도우 정확도를 직접 비교하기 어려움).", ""]
    done = []
    for exp_id in EXPERIMENTS:
        path = os.path.join(OUT_DIR, f"{exp_id}.json")
        if not os.path.exists(path):
            lines.append(f"| {exp_id} | {diff(exp_id)} | (미실행) |" + " |" * (5 + len(CLASSES)))
            continue
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        done.append((exp_id, r))
        vm, vs = video_level(exp_id, common)
        r["video_level"] = (vm, vs)
        lines.append(
            f"| {exp_id} | {diff(exp_id)} | {r['n_windows']} | {r['acc_mean']*100:.1f} ± {r['acc_std']*100:.1f} | "
            f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} | {vm*100:.1f} ± {vs*100:.1f} | "
            f"{r['train_acc_mean']*100:.1f} | "
            + " | ".join(f"{r['per_class'][c]['f1']:.2f}" for c in CLASSES) + " |")
    lines += ["", "## 실험별 진단 · 바꾼 것 · 결과 · 해석", ""]
    for exp_id, e in EXPERIMENTS.items():
        lines += [f"### {exp_id}", "",
                  f"- **진단:** {e['diagnosis']}",
                  f"- **바꾼 것:** {e['change']}  (`{diff(exp_id)}`)"]
        r = dict(done).get(exp_id)
        if r:
            lines.append(f"- **결과:** 정확도 {r['acc_mean']*100:.1f} ± {r['acc_std']*100:.1f}%, macro-F1 "
                         f"{r['macro_f1_mean']:.3f}, 영상 단위 {r['video_level'][0]*100:.1f}%, "
                         f"학습 {r['train_acc_mean']*100:.1f}%  (그림: `results/experiments/{exp_id}.png`)")
        else:
            lines.append("- **결과:** (미실행)")
        lines += [f"- **해석 · 다음:** {e['interpretation'] or '(작성 전)'}", ""]
    for note_id, e in NOTES.items():
        lines += [f"### {note_id} (재학습 없는 분석)", "",
                  f"- **진단:** {e['diagnosis']}", f"- **바꾼 것:** {e['change']}",
                  f"- **해석 · 다음:** {e['interpretation']}", ""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
