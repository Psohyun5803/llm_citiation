# Llama 분석 이어가기 (서버 이전 후)

## 셋업
```bash
git checkout llama-analysis
python3 -m venv venv && venv/bin/pip install -r requirements.txt
# .env (OPENAI_API_KEY) 별도 복사, Llama-3.1-8B-Instruct HF 접근 권한 필요
gunzip -k data/llama_reference/llama_outcomes_v3_analysis_{train,test}.jsonl.gz
```

## git에 없는 파일 (GitHub 100MB 제한) — 필요할 때 GPU로 재생성
| 파일 | 크기 | 재생성 | 쓰는 스크립트 |
|---|---|---|---|
| results/llama31_8b_fixed/attn_train.npz | 425MB | 14_extract_source_attention.py (run_llama_reference.sh 참고) | dominance_eval, 48, 49, 51, 52, 53, 55 |
| results/llama31_8b_fixed/attn_test.npz | 106MB | 위와 동일 | 위와 동일 |
| results/llama31_8b_fixed/answer_features/af_train.npz | 158MB | 42_answer_features.py (run_answer_features.sh 참고) | 53, 55 |

56_path_patching_mis.py 는 위 파일 없이 돌아감 (모델 + data/llama_reference + 판정 라벨만 사용).

## 다음 실험: path patching (MIS가 critical head를 따르지 않는 이유)
```bash
# 1) 동작 확인 (몇 분)
venv/bin/python src/popqa_pilot/56_path_patching_mis.py --device cuda:0 --limit 3 \
    --out results/llama31_8b_fixed/path_patching/pp_smoke.jsonl
# 2) 본 실행: MIS 283 + FAB 68 + C 300, (row,target)당 forward 38회 -> 4090 기준 대략 1~3시간
venv/bin/python src/popqa_pilot/56_path_patching_mis.py --device cuda:0 \
    --out results/llama31_8b_fixed/path_patching/pp.jsonl
venv/bin/python src/popqa_pilot/56_path_patching_mis.py --summarize --out results/llama31_8b_fixed/path_patching/pp.jsonl
# 3) 효과가 큰 receiver layer가 나오면 head 단위로: --head-receivers <layer> ...
```
smoke 결과에서 확인할 것: p_clean argmax == cited (스킵 안 됨), effects["total"]이 44번 steering 결과(steer_test.jsonl의 critical|1.0)와 같은 방향.

## 지금까지 결론 (2026-11-30)
- MIS: critical head는 지지 source를 이미 보고 있음(76%), 지지 source 방향 steering으로 교정 9/66(rand_same 5/66) -> 병목은 head 이후 readout (intervention_by_type/summary.log)
- FAB 14건 수동 재레이블: 진짜 오답 4 / 정답이지만 근거 없음 6 / 추론·라벨 경계 4 (fab_manual_review.md)
- 실용적으로 성립하는 개입: D 기반 선택적 인용 생략 (precision 0.9873 -> 0.9972 @ coverage 80%)
