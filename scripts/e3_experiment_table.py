"""
Build docs/EXPERIMENT_LOG.md from the experiment table (scripts/experiments.py) and the results
(results/experiments/<ID>.json). Every number in the report comes from this file.

    python scripts/e3_experiment_table.py
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Korean text and symbols in the Windows console
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from experiments import BASE, EXPERIMENTS, config  # noqa: E402
from utils.exp_core import OUT_DIR  # noqa: E402
from utils.exp_data import CLASSES  # noqa: E402

OUT = os.path.join(ROOT, "docs", "EXPERIMENT_LOG.md")


def diff(exp_id):
    e = EXPERIMENTS[exp_id]
    if e["parent"] is None:
        return "-"
    return ", ".join(f"{k}: {config(e['parent'])[k]} → {v}" for k, v in e["set"].items())


def main():
    lines = ["# 실험 기록 (자동 생성: scripts/e3_experiment_table.py)", "",
             "평가: 영상 단위 5-fold 교차검증 × seed 3개 (42, 43, 44), 30 epoch 고정, 검증 fold로 모델 선택 안 함.",
             "정확도·macro-F1은 seed 3개의 평균 ± 표준편차. '움직이는 윈도우'는 몸 관절 평균 속도 0.1 m/s 이상인 윈도우로, "
             "모든 실험을 같은 기준으로 비교하기 위한 공통 지표.", "",
             f"기본 설정: `{json.dumps(BASE, ensure_ascii=False)}`", "",
             "## 요약 표", "",
             "| ID | 바꾼 설정 | 윈도우 | 정확도 | macro-F1 | 움직이는 윈도우 정확도 | 학습 정확도 | "
             + " | ".join(f"F1 {c}" for c in CLASSES) + " |",
             "|---|---|---|---|---|---|---|" + "---|" * len(CLASSES)]
    done = []
    for exp_id in EXPERIMENTS:
        path = os.path.join(OUT_DIR, f"{exp_id}.json")
        if not os.path.exists(path):
            lines.append(f"| {exp_id} | {diff(exp_id)} | (미실행) |" + " |" * (5 + len(CLASSES)))
            continue
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        done.append((exp_id, r))
        a = r["active"]
        lines.append(
            f"| {exp_id} | {diff(exp_id)} | {r['n_windows']} | {r['acc_mean']*100:.1f} ± {r['acc_std']*100:.1f} | "
            f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} | {a['acc_mean']*100:.1f} | "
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
                         f"{r['macro_f1_mean']:.3f}, 움직이는 윈도우 {r['active']['acc_mean']*100:.1f}%, "
                         f"학습 {r['train_acc_mean']*100:.1f}%  (그림: `results/experiments/{exp_id}.png`)")
        else:
            lines.append("- **결과:** (미실행)")
        lines += [f"- **해석 · 다음:** {e['interpretation'] or '(작성 전)'}", ""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
