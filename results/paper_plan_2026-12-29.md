# 논문 구성안: 인용 교정 중심 (2026-12-29)

상세 수치와 방법은 `results/report_2026-12-23.md`에 있습니다. 이 문서는 논문에 들어갈 주장, figure, 표, 서론 재료를 정리합니다. 각 항목에 **상태**를 붙였습니다. ✅ 결과 있음 · 🛠 결과는 있고 그림만 필요 · ⏳ 실행 중 · ⬜ 아직 안 함.

---

## 1. 한 문장 요약과 주장

**한 문장.** LLM이 인용할 출처는 특정 attention head 집단(mover)이 정하고, 그 선택은 앞 층 head들의 경쟁으로 결정된다. 모델 안의 판독 신호(reader)로 이 선택을 고칠 수 있다. 교정은 추가 모델 없이, 데이터셋에 맞춘 조정 없이 외부 NLI 검증과 같은 정확도를 낸다.

**주장 (논문의 contribution 후보)**

| # | 주장 | 근거 | 상태 |
|---|---|---|---|
| C1 | 인용 번호를 정하는 head 집단(mover)이 있고, 이것으로 인용을 원하는 출처로 옮길 수 있다 | 무작위 대상 hit: Llama 0.98, Qwen·Mistral 약 0.6, Gemma 0.18. reader·무작위 head 0.003 이하. retrieval head·QRHead보다 강함(Holm p = 0.002) | ✅ |
| C2 | 출처를 읽는 head(reader)와 인용을 정하는 head(mover)는 다르고, reader는 mover에 정보를 넘기지 않는다 | 이중 해리, 순위상관 0~0.27. reader → mover query 경로 제거 시 정답 인용 유지 0.99~1.00(대조군과 같음) | ✅ |
| C3 | mover의 선택은 앞 층(L13~17) head들이 쓰는 신호로 정해지고, 이 head들은 정답 쪽과 반대쪽으로 나뉘어 경쟁한다 | 앞 층 경로 제거 시 정답 인용 유지 0.80~0.87(대조군 0.99~1.00). 반대쪽 head 제거 시 전달 실패 교정: Llama 0.47, Mistral 0.24 | ✅ (Gemma 제외) |
| C4 | reader 신호와 기준값 하나로 모델·데이터셋에 상관없이 인용을 고친다 | τ를 PopQA Llama에서 한 번만 정함. 4개 모델 × PopQA·NQ·HotpotQA에서 대부분 유의한 이득 | ✅ |
| C5 | 이 교정은 외부 NLI 검증(TRUE, 11B)과 정확도가 같고 추가 비용이 없다 | 16개 설정 합계: 0.966 vs 0.967 (LLM 판정), 0.894 vs 0.886 (정답 문서) | ✅ |
| C6 | 문맥이 길어 인용 오류가 많을수록 교정 이득이 커진다 | NQ20 끝 위치 +0.10 (Llama). 4개 모델 확장 중 | ⏳ |
| C7 | 여러 신호를 합친 목표 선택기가 교정 상한을 올린다 | 토큰별 attention 수집 중 | ⏳ |
| C8 | **다중 인용: 답을 쓰는 동안의 head attention으로 인용 묶음을 정하면 빠진 근거가 대부분 채워진다** | HotpotQA 근거 F1 +0.045~+0.115 (4개 모델, 모두 p < 0.001). 근거 둘 다 인용 Llama 0.47 → 0.80. TRUE 보충 +0.004~0.012, 단어 겹침 −0.24~+0.027. 규칙은 HotpotQA10 Llama에서 한 번만 정함 | ✅ (무작위 head 대조 ⏳) |

---

## 2. 서론 (Introduction) 재료

### 2.1 문제 제기
- 검색 기반 생성(RAG)에서 인용은 답의 근거를 보여 주는 장치입니다. 그런데 모델은 답을 맞히고도 엉뚱한 출처를 인용하는 경우가 많습니다.
- 문맥이 길어지면 이 문제가 커집니다. 정답 문서가 가운데 있거나 문서가 많을수록 인용 정확도가 떨어집니다.
  - 우리 데이터: NQ20 끝 위치의 정답 문서 기준 인용 정확도 0.693 vs NQ10 처음 0.844
- 지금의 해법은 대부분 사후 검증입니다. 생성이 끝난 뒤 NLI 모델이나 LLM으로 인용을 다시 판정하고 고칩니다. 이 방식은 문장마다 큰 모델을 여러 번 더 호출해야 합니다.
  - 우리 데이터: TRUE 기준 행당 2~6회

### 2.2 빈 곳 (gap)
- 모델 안에서 "어느 출처를 인용할지"가 어디서 정해지는지 모릅니다.
- 문헌의 retrieval head·QRHead는 "어디를 읽는가"를 설명하지만, 인용 번호를 움직이지는 못합니다.
  - 우리 결과: 같은 steering에서 mover보다 hit가 0.17~0.96 낮음 (C1)
- 그래서 모델 안의 신호로 인용을 고치는 방법이 없었습니다.

### 2.3 우리가 보인 것 (서론 마지막 문단의 contribution 목록)
1. 인용 결정 head(mover)를 찾고 인과적으로 검증했습니다. 4개 모델 모두에서 이 head들만 인용을 움직입니다 (C1).
2. 읽기와 인용 결정이 분리돼 있고, 둘은 앞 층의 같은 신호를 병렬로 읽습니다. 인용 오류의 일부는 이 앞 층 경쟁에서 생깁니다 (C2, C3).
3. 이 구조를 이용해 추가 모델 없이 인용을 고치는 규칙을 제안합니다. 한 설정에서 정한 기준값 하나로 4개 모델과 3개 데이터셋에 옮겨 가고, 외부 NLI 검증과 정확도가 같습니다 (C4, C5).
4. 긴 문맥에서 이득이 커지고 (C6), 목표 선택을 개선하면 교정 상한이 오릅니다 (C7). ⏳ 결과에 따라 문장 조정.

### 2.4 서론 Figure 1 (개념도) 🛠
- 왼쪽: 문서 → 앞 층 head(L13~17, 정답 쪽 / 반대쪽 경쟁) → reader(판독) / mover(인용 결정) 병렬 → `[k]`
- 오른쪽: 교정 루프. reader share 비율 ≥ e^τ면 인용을 reader 목표로 교체. 외부 NLI 없이 동작.
- 예시 한 줄: 실제 오인용 사례 하나와 교정 결과(report 6.4나 NQ 사례에서 고름)

---

## 3. 본론 Figure·표 목록

| 번호 | 내용 | 데이터 / 스크립트 | 상태 |
|---|---|---|---|
| **Fig 2** | reader/mover 산점도: head별 추적 지표 vs 인용 이동 효과, 4개 모델 패널 | `results/figures/reader_mover_scatter*.png`, `16_reader_mover_scatter.py` | ✅ (그림 있음, 4패널로 합치기) |
| **Fig 3** | 무작위 대상 hit 막대: mover / reader / 무작위 head / retrieval head / QRHead, 4개 모델, 95% CI | `results/v4*/necessity_summary.json`, `necessity_bl.jsonl`, `figures/stats.json` | 🛠 |
| **Fig 4** | 이중 해리: mover 제거 vs reader 제거, mover 밀기 vs reader 밀기 (2×2 효과 크기), 4개 모델 | `results/v4*/necessity_summary.json` | 🛠 |
| **Fig 5** | 전달 경로: (a) reader → mover 경로 제거/증폭 vs 대조군, (b) 앞 층 UP+ 제거(정답 유지), UP− 제거(전달 실패 교정) vs 대조군, 3개 모델 | `results/route_patch/*/summary{,_up}.json`, `53_route_patch.py` | 🛠 |
| **Fig 6** | (선택) 앞 층 head 지도: 층×head 격자에 mover 쪽으로 미는 정도(정답 쪽 빨강, 반대쪽 파랑), Llama | `results/route_patch/llama/rows.jsonl`의 push 평균 | 🛠 |
| **Fig 7** | 교정 규칙 forest plot: 설정별 (규칙 − 개입 없음) 95% CI, 4개 모델 × PopQA / NQ9 처음·가운데·끝 / HotpotQA9, LLM 판정 | `results/figures/universal_gate_nli{,_mm9}.json` | 🛠 |
| **Tab 1** | 교정 규칙 vs 외부 NLI(TRUE): 정확도 2개 기준 + 비용(행당 추가 호출) | `results/nli_rerank/compare.json` | ✅ |
| **Fig 8** | 문맥 길이와 교정 이득: 문서 수(5·9·10·20) × 정답 위치별 개입 없음 / 규칙 인용 정확도, 4개 모델 | `results/longctx/`, `results/litm_steer/` | ⏳ |
| **Fig 9** | 교정의 세 단계: 감지(AUC) / 실행(oracle 교정률) / 목표 선택(reader 목표 정확도)으로 병목 보여 주기, 목표 선택기 개선 전후 | `figures/stats.json`, `litm9/*`, 선택기 결과 | ⏳ |
| **Tab 2** | 오류 분해: 전달 실패 / 읽기 실패 / 채점상 오인용(근거 여러 개), LLM 판정 보정 전후 | report 6.6 표 + 읽기 실패 특징 분석 | 🛠 (표로 정리) |
| **Fig 10** | 다중 인용: 근거 F1과 근거 둘 다 인용, 개입 없음 / attention 묶음 규칙 / 단어 겹침 / TRUE 보충, 4개 모델 (+ 무작위 head·전체 head 대조) | `results/figures/multi_rule.json`, `56_token_reader.py`, `57_multi_rule.py` | ✅ (대조 ⏳) |

**부록 후보**
- 판정기 검증: TRUE vs LLM κ (PopQA 0.83, NQ 0.61, HotpotQA 0.25) ✅
- mover 선택의 안정성: train 절반 교차 검증(상위 10개 중 8~9개 겹침) ✅
- τ 민감도: τ 0.5 / 0.7 / 1.0에서 손해 없음 ✅
- 문서 9개 steering 힘(모델별 hit) ✅
- HotpotQA 다중 인용 steering 상세(6.4) ✅
- ALCE(ASQA·QAMPARI) 적용 결과와 상한 계산: 오인용 4.9%, 그중 reader 목표가 맞는 것 4~7건 → 상한 약 0.3% ✅ (한계 절에)
- 통계 방법: 질문 단위 bootstrap, 부호 뒤집기 순열 검정, Holm 보정 ✅

---

## 4. 실험 설정 요약 (Method 절 재료)

- **모델:** Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-2-9B-it (TransformerLens)
- **데이터:** PopQA(head 선정과 τ 결정), NQ Lost-in-the-Middle(문서 9·10·20개, 정답 위치 처음·가운데·끝), HotpotQA distractor(근거 문단 2개, 다중 인용)
- **head 선정**
  - reader: 인용 시점에 정답 문서를 추적하는 head 상위 3개(CITE3)와, 답을 쓰기 전 오인용/정답 구분 AUC 상위 3개(PRE3)
  - mover: train에서 해당 head를 밀었을 때 인용이 목표로 옮겨 가는 효과 상위 10개(STEER10)
  - 모두 PopQA train에서만 고르고 다른 데이터에는 그대로 씁니다.
- **교정 규칙:** t = reader share 1위, m = 원래 인용. log(share[t]/share[m]) ≥ τ면 m → t. τ는 PopQA Llama train에서 한 번만 정함(LLM 판정 0.7, 정답 문서 1.0).
- **평가:** 정답 문서 기준과 LLM 판정(gpt-4o-mini, 문장을 뒷받침하는 문서 목록) 두 가지. TRUE NLI로 판정기 검증.
- **통계:** 질문 단위 bootstrap 95% CI(2,000회), 부호 뒤집기 순열 검정(10,000회), 모델 안 Holm 보정.

---

## 5. 리뷰어 예상 질문과 답

| 질문 | 답 | 근거 상태 |
|---|---|---|
| 교정 이득이 작지 않나? | 원래 정확도가 높은 설정에서는 여지 자체가 작습니다. 남은 오류 대비로는 최대 3분의 1을 고칩니다. 문맥이 길어 오류가 많은 설정에서는 +0.10입니다 | ✅ / ⏳ (C6) |
| 그냥 NLI로 고치면 되지 않나? | 정확도가 같고, NLI는 문장마다 11B 모델을 2~6번 더 돌립니다. 생성 중에 바로 쓸 수 있습니다 | ✅ |
| steering이 꼭 필요한가? | 인용이 하나일 때는 번호 바꿔 쓰기와 같습니다. steering은 mover가 인용을 정한다는 인과 증거입니다. 방법으로는 바꿔 쓰기를 씁니다 | ✅ |
| head 선정이 사후적이지 않나? | train 절반으로 고른 mover가 다른 절반에서도 무작위의 10배 이상 효과가 있습니다. 앞 층 head는 선정용 절반과 평가용 절반을 나눴습니다 | ✅ |
| 판정 기준에 따라 결과가 바뀌지 않나? | 두 기준 모두로 보고합니다. PopQA는 두 기준이 거의 같고, NQ·HotpotQA는 차이를 따로 분석했습니다 | ✅ |
| 큰 모델에서도 되나? | 7~9B만 봤습니다 | ⬜ (한계로 명시하거나 13B 이상 하나 추가) |
| 긴 답 벤치마크(ALCE)에서는? | 오류의 대부분이 오인용이 아니라 근거 없는 내용과 인용 누락이라 교정 대상이 적습니다(상한 약 0.3%). 적용 범위로 명시합니다 | ✅ |
| 다중 인용에서는? | ⏳ 결과에 따라 C8 또는 한계 | ⏳ |

---

## 6. 남은 일 (순서)

1. ⏳ 문서 20개 NQ, Qwen·Mistral·Gemma 생성(두 토큰 번호도 처리) → 교정 규칙 적용 → Fig 8
2. ⏳ 토큰별 attention 수집 완료 → 목표 선택기(PopQA에서 학습, 다른 곳에 그대로) → Fig 9 / 다중 인용 규칙 → Fig 10
3. 🛠 Fig 2~7, Tab 1~2 그리기
4. ⬜ (선택) 13B 이상 모델 하나로 C1·C4 재현
5. ⬜ 관련 연구 정리: ALCE, Lost in the Middle, retrieval head, QRHead, TRUE, attention 기반 출처 추적·위치 편향 보정 연구. 인용 정보는 원문으로 확인한 뒤 적습니다.
