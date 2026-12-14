# LLM citation: 인용 출처 선택의 메커니즘 분석

Llama-3.1-8B-Instruct가 RAG 답변에서 **어느 문서를 인용할지 정하는 내부 경로**를 분석하고, 잘못된 인용(MIS)을 내부 신호로 감지·교정하는 프로젝트입니다.

- 라벨: **C**(정답 + 정답 문서 인용) / **MIS**(정답이지만 다른 문서 인용) / **FAB**(어느 문서에도 없는 내용)
- 핵심 결과: 문서를 "읽는" **reader head**와 인용 숫자를 "쓰는" **mover head**가 분리되어 있다. reader 신호로 MIS를 감지하고 mover를 steering하면 PopQA v4 test에서 MIS의 57–73%를 교정한다 (C 유지 0.97–0.99). Qwen2.5-7B에서도 재현.

## 보고서 (여기부터 읽으세요)

| 문서 | 내용 |
|---|---|
| [results/v4/report_2026-12-09.md](results/v4/report_2026-12-09.md) | **메인 보고서.** v4 데이터셋, reader head 선택, 개입 실험(A–C, writer 탐색, stage 2/3), ALCE 외부 벤치마크(7.10), Qwen 재현(7.11), 한계, 다음 단계 |
| [results/v4/related_work_2026-12-10.md](results/v4/related_work_2026-12-10.md) | 관련 연구와 novelty 정리 |
| [results/label_audit.md](results/label_audit.md) | 이전(v3) 라벨 감사 — v4 재설계의 근거 |
| [results/llama31_8b_fixed/NEXT_STEPS.md](results/llama31_8b_fixed/NEXT_STEPS.md), [fab_manual_review.md](results/llama31_8b_fixed/fab_manual_review.md) | v3 단계(3문서) 메모 |
| [RUN_OTHER_MODEL.md](RUN_OTHER_MODEL.md) | v3 단계 파이프라인을 다른 모델로 돌리는 법 (v4는 아래 참고) |

### 결과 한눈에

| 실험 | 결과 | 위치 |
|---|---|---|
| PopQA v4, Llama stage 2 (test) | STEER10 b2: acc 0.964 / C keep 0.989 / MIS fix 0.654; gated STEER6 b5: 0.963 / 0.992 / 0.591 | 보고서 7.7 |
| reader vs mover 인과 분리 | reader steering → 인용 이동 0, mover → 무작위 target 97.8% | 보고서 7.5, 7.9 |
| ALCE ASQA / QAMPARI (gpt-4o-mini judge) | citation recall/precision 차이 ±0.5pt (효과 없음) | 보고서 7.10 |
| ALCE 실패 유형 분해 | MIS는 문장의 ~5%뿐, 대부분 FAB·인용 누락; reader target이 정답 문서인 비율 5–17% | 보고서 7.10.1 |
| ALCE reader/mover 분리 | mover b5 이동 65–80%, reader 0% (역방향) → 구조는 유지 | 보고서 7.10.2 |
| Qwen2.5-7B 재현 | reader/mover 분리 재현, STEER10 b5 MIS fix 0.728 (Llama와 동일) | 보고서 7.11 |

## 진행 중 / 미완료 (2026-12-11 GPU 장애로 중단)

| 작업 | 상태 | 재개 명령 |
|---|---|---|
| Mistral-7B-Instruct-v0.3 재현 | 생성 4,561/19,740행에서 중단. `results/v4_mistral/`은 부분 결과 (사용 금지, `INCOMPLETE.md`) | `G1=<gpu> G3=<gpu> nohup bash src/popqa_v4/run_mistral.sh > logs/mistral_pipeline.log 2>&1 &` (shard에서 이어서 생성) |
| Lost-in-the-Middle NQ (10/20문서, 정답 위치 3종) steering | 스크립트·데이터 준비 완료, 모델 실행 전 | `CUDA_VISIBLE_DEVICES=<gpu> venv/bin/python src/alce/44_litm_steer.py --shard 0 --nshards 2` (+ shard 1), 이후 `--summary` |
| ALCE 공식 TRUE judge 재평가 | 디스크 50GB 필요 (모델 45.5GB) | `venv/bin/python src/alce/41_alce_eval.py --dataset asqa --judge true` (qampari도) |

GPU 지정: 스크립트의 `G1`/`G3` 기본값은 이전 서버의 GPU UUID입니다. 새 서버에서는 `G1=0 G3=1`처럼 환경변수로 덮어쓰세요.

## 새 서버로 옮기기

git에는 코드·보고서·요약 JSON만 있고, 큰 파일(npz, 생성 결과 jsonl, judge 캐시, 원본 데이터, 로그)은 Hugging Face 비공개 dataset 저장소 [`sso5803/StoS`](https://huggingface.co/datasets/sso5803/StoS)에 있습니다. 목록은 [hf_manifest.tsv](hf_manifest.tsv) (275개, 5.6GB).

```bash
git clone <this repo> llm_citation && cd llm_citation
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -m nltk.downloader punkt punkt_tab          # ALCE 평가용
huggingface-cli login                                       # HF 토큰 (모델 접근 + 데이터 다운로드)
venv/bin/python tools/hf_sync.py download --repo sso5803/StoS
echo 'OPENAI_API_KEY=...' > .env                            # gpt-4o-mini judge (코드가 내부에서만 읽음)
```

- 모델(HF 캐시, 새 서버에서 다시 받음): `meta-llama/Llama-3.1-8B-Instruct`(gated), `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`
- HF에 올리지 않은 것: `results/full/internals_{train,test}/` (17GB, v3 단계 residual 덤프, v4에서 미사용, 재생성 가능). 필요하면 이전 서버에서 `tools/hf_sync.py upload --repo sso5803/StoS --with-internals`.
- 모델 선택: `CITE_MODEL_ID`, 결과 경로: `V4_RES`, 생성 경로: `V4_GEN` 환경변수 (기본값 = Llama, `results/v4`, `data/popqa_v4`). 예시는 `src/popqa_v4/run_qwen.sh`.

## 디렉터리 구조

```
src/popqa_v4/      v4 파이프라인 (메인): 01 build → 02 generate → 04 judge → 05 attention → 06 KL/head → 07 두 축
                   → 08 오프라인 감지·교정 → 09/10 head 개입 → 11/12 writer 탐색 → 13 방법 비교 → 14 target 변형 → 15 steering set
                   run_full_chat.sh (Llama), run_qwen.sh, run_mistral.sh
src/alce/          30–33 ALCE 초기 분석, 40 ALCE steering 생성, 41 평가(gpt / TRUE), 42 실패 유형, 43 reader/mover 분리, 44 Lost-in-the-Middle
src/popqa_pilot/   v1–v3 단계 스크립트 (3문서, critical head, path patching 등)
third_party/ALCE/  공식 ALCE eval.py, utils.py, prompts (수정 없음)
tools/hf_sync.py   HF 업로드/다운로드
data/popqa_v4/     v4 instance·생성·판정 (HF)          data/popqa_v4/{qwen,mistral}/  다른 모델
data/alce_raw/     ALCE 데이터 (HF)                     data/litm_raw/  Lost-in-the-Middle NQ (HF)
results/v4/        Llama v4 결과 + 메인 보고서          results/v4_qwen/, results/v4_mistral/
results/alce_steer/  ALCE steering 생성·평가·분석       results/alce/  ALCE 초기 분석
results/llama31_8b_fixed/, results/full/, results/v3/  v3 단계 결과
```
