# 관련 연구 정리와 novelty 점검 (2026-12-10)

우리 연구: Llama-3.1-8B-Instruct, PopQA v4 (문서 K=5, 정답 문서 1개 + 같은 문서에서 뽑은 방해 문서 4개), `[k]` 인용.
- 질문: 여러 문서 중 **어느 문서를 인용하는가** (source selection)
- 오류 유형: MIS (정답 문서가 있는데 다른 번호 인용) vs FAB (어느 문서에도 없는 내용)
- 주요 결과:
  - reader head(감지용)와 mover head(개입용)가 분리됩니다.
  - reader 신호(D, comp)로 감지합니다(MIS vs C AUC 0.985, FAB vs MIS 0.813).
  - reader가 본 문서 쪽으로 mover를 steering하면, gold 없이 인용 정확도가 0.928에서 0.963으로 오르고 C는 99% 유지됩니다.

확인 수준: [본문] = 논문 본문을 직접 읽음, [초록] = 초록이나 검색 요약만 봄.

---

## 1. 가장 가까운 연구 (반드시 인용하고 차별점을 밝혀야 함)

### van Dort & Heuss (2026.06), "How Do LLMs Cite? A Mechanistic Interpretation of Attribution in RAG" — arXiv 2606.28358 [본문]
- **같은 모델(Llama-3.1-8B-Instruct), 같은 데이터 계열(PopQA 변형), 같은 도구(TransformerLens)입니다.** 리뷰어가 가장 먼저 비교할 논문입니다.
- **질문:** 인용을 **붙일지 말지**(`' ['` vs `'.'` logit 차이)를 봅니다. 문서는 1개뿐이고 관련 문서 또는 방해 문서를 넣습니다. **어느 문서를 고르는지는 다루지 않습니다.**
- **방법:** activation patching만 썼습니다. path patching은 future work로 남겼고, DLA는 없습니다. 성분 출력을 α배 하는 scaling을 했습니다.
- **찾은 성분:** L15H8(망가뜨리면 인용의 60% 이상이 사라짐), L24H13(뒤쪽 결정 head), MLP0(entity enrichment), MLP16, 처리 구간 L10–20. 결론은 "단일 citation head는 없고, entity co-reference에 기대는 분산된 ensemble"이라는 것입니다.
- **오류 유형:** 빠뜨린 인용 / 불필요한 인용만 있습니다. **MIS나 FAB 구분은 없습니다.**
- **개입:** 빠뜨린 인용의 90% 이상을 복구하고, 불필요한 인용은 9/13을 억제했습니다. HotpotQA로 옮기면 효과가 매우 낮습니다(엄격 기준 정답 인용 0.001 → 0.024).
- **우리와의 관계:** 우리 patching 상위 목록에도 L15H8(+0.054)이 나옵니다. 일관성을 보이는 근거로 쓸 수 있습니다.
- **차별점**
  - 여러 문서 중 어느 문서를 고르는지
  - 오류 유형을 나눠서 봄
  - reader와 mover의 분리
  - 감지기와 steering을 결합한 교정

### FACTUM (Dassen et al., 2026.01, arXiv 2601.05866) [본문 일부]
- **모델과 데이터:** Llama-3.2-3B와 Llama-3.1-8B. TREC NeuCLIR 보고서 생성(문서 최대 15개). 인용 형식은 `[Source: k]`입니다.
- **목표:** 인용 토큰 단위로 "인용한 문서가 그 내용을 뒷받침하는지"를 이진 분류합니다. 라벨은 70B judge가 붙였고, 사람과의 일치도는 κ 0.68입니다.
- **신호:** 네 가지입니다.
  - CAS: attention 가중 문맥과 인용 토큰 상태의 정렬
  - BAS: BOS에 가는 attention
  - PFS: FFN update의 크기
  - PAS: attention과 FFN의 정렬
  - 모두 레이어별로 모은 통계이고, 특정 head를 지정하지 않습니다.
- **결과:** AUC 최고 0.737입니다. 기준선보다 최대 37.5% 좋습니다.
- **개입은 없습니다.** 잘못된 문서 인용과 지어낸 내용을 하나의 범주로 묶습니다.
- **차별점**
  - 우리는 MIS와 FAB를 나눕니다.
  - head 단위로 해석 가능한 두 지표(D, comp)를 씁니다.
  - 감지에서 끝나지 않고 인과적 교정까지 합니다.
  - 데이터가 달라 AUC를 직접 비교할 수는 없습니다. 같은 v4 데이터에서 FACTUM 특징을 기준선으로 돌리는 것을 권장합니다.

### Caruzzo et al. (2026.07, NeurIPS 2026), "Deceptive Grounding: Entity Attribution Failure in Clinical RAG" — arXiv 2607.09349 [초록]
- 실제 문서에 근거하면서 엔터티 X의 근거를 Y에 붙이는 실패를 다룹니다. 우리의 MIS와 비슷한 현상입니다.
- 기존 faithfulness, hallucination, citation 검사로는 잡히지 않는다고 보고합니다. 발생률은 7.8%이고, 최근 승인된 약물에서는 13.6%입니다.
- 행동 수준의 분석과 검증기만 다루고, 메커니즘 분석은 없습니다.
- **우리에게 쓸모:** "MIS는 기존 검사로 잡히지 않는 실제 문제"라는 동기 설명에 인용할 수 있습니다.

---

## 2. head 단위 메커니즘 / 감지

| 연구 | 내용 | 우리와의 관계 |
|---|---|---|
| **Retrieval Head** (Wu et al., ICLR 2025, 2404.15574) [초록] | needle-in-a-haystack에서 문맥을 복사하는 head. 희소하고, 보편적이며, 인과적이라고 보고합니다. | 우리 reader는 "문서를 보는 head"인데 **출력에 인과적이지 않았습니다.** attention 추적이 곧 인과적 역할이라는 가정에 반하는 결과입니다. |
| **QRHead** (Zhang et al., EMNLP 2025, 2506.09944) [초록] | query 기준 attention 질량으로 head를 고르고, 문서 rerank에 씁니다. | 우리 reader(D 지표)와 같은 계열입니다. 우리는 이것을 **오류 감지와 교정 대상 선택**에 씁니다. QRHead 점수를 감지 기준선으로 넣을 수 있습니다. |
| **ReDeEP / AARF** (Sun et al., ICLR 2025, 2410.11414) [초록] | copying head(외부 지식)와 knowledge FFN(기억)의 불균형으로 RAG 환각을 설명합니다. 감지하고, 두 성분의 기여를 조절합니다. | 우리 FAB의 대부분(parametric 354/396)이 이 설명에 해당합니다. 다만 ReDeEP는 답의 내용을 다루고 **인용 번호**는 다루지 않습니다. |
| **CoDA** (Shi et al., ACL 2026 Findings) [초록] | 복사가 소수의 head에만 있는 것이 아니라고 봅니다. evidence에 정렬된 value를 증폭해 환각을 줄입니다. | 내용 충실도를 다룹니다. 인용 선택은 다루지 않습니다. |
| **Lookback Lens** (Chuang et al., EMNLP 2024, 2407.07071) [초록] | head별 (문맥 attention / 생성 토큰 attention) 비율에 선형 분류기를 붙여 문맥 환각을 감지합니다. | 우리 comp와 H 지표의 가까운 기준선입니다. v4에서 비교를 권장합니다. |
| **ARC-JSD** (Li et al., 2505.16415) [본문 일부] | 문장을 빼기 전후의 JSD로 답의 근거 문장을 찾습니다. head와 MLP별 JSD로 성분을 찾고, gating으로 환각을 줄입니다. | 우리 KL/JS 분석과 겹칩니다(우리는 attention 분포 KL을 썼고, 효과가 거의 없었습니다). 출처를 바꾸는 개입은 하지 않습니다. |
| **CrAM** (2406.11497) [초록] | 신뢰도가 낮은 문서에 가는 attention을 줄이도록 head를 수정합니다(오정보 대응). | 여러 문서 설정에서 head의 attention을 수정한다는 점이 가깝습니다. 목적은 오정보 무시이고, 인용은 다루지 않습니다. |
| **LLMs Know More Than They Show** (2410.02707) [초록] | 내부 표현에는 정답 정보가 있는데 출력에서는 틀립니다. | 우리 결과와 같은 맥락입니다. reader는 MIS의 78%에서 정답 문서를 보는데 다른 번호를 인용합니다. 이 연구를 **source 수준**에서 보여준 것으로 제시할 수 있습니다. |

## 3. attention steering

| 연구 | 내용 | 우리와의 관계 |
|---|---|---|
| **PASTA** (Zhang et al., ICLR 2024, 2311.02262) [초록] | 사용자가 강조한 구간 쪽으로 일부 head의 attention을 재조정합니다. **steering 효과로 head를 고르는 profiling 단계**가 있습니다. | **우리 steering map 기반 head 선택과 방법론이 겹칩니다.** 반드시 인용해야 합니다. 차별점: 우리 목표는 인용 번호이고, 대상 문서를 모델 내부 reader가 정합니다(사람의 강조나 gold가 아님). |
| **AutoPASTA** (2409.10790) [초록] | 모델이 스스로 핵심 문장을 고르고 그쪽으로 steering합니다. open-book QA에서 효과가 있습니다. | "모델이 스스로 대상을 정한다"는 아이디어가 가깝습니다. 다만 프롬프트로 대상을 정하고, 우리는 **head attention 신호**로 정합니다. |
| **ContextFocus** (2601.04131) [초록] | 문서와 기억이 충돌할 때 activation steering으로 문맥 충실도를 높입니다. | 우리 FAB 처리(parametric) 쪽과 관련됩니다. |

## 4. 사후 attribution (self-citation 대안)

| 연구 | 내용 | 우리와의 관계 |
|---|---|---|
| **ContextCite** (NeurIPS 2024, 2409.00729) | ablation 기반 대리 모델로 답의 근거 문맥을 찾습니다. | 생성 뒤에 인용을 다시 다는 방식입니다. 우리 A(오프라인 교정)와 비교할 기준선입니다. |
| **AT2** (2504.13752) | **head별 attention을 특징으로 삼고**, ablation 신호로 가중치를 학습합니다. | "reader attention으로 출처를 판정한다"는 점이 겹칩니다. AT2는 사후 attribution이고 오류 유형 구분이나 개입은 없습니다. |
| **MIRAGE** (EMNLP 2024, 2406.13663) | saliency로 답 토큰과 근거 문서를 연결합니다. self-citation이 불충실하다고 지적합니다. | 동기 설명에 쓸 수 있습니다(self-citation은 모델의 실제 문맥 사용을 반영하지 않음). |
| **CiteFix** (2504.15629) | 생성 뒤 후처리로 인용을 교정합니다. | 비교할 기준선입니다. |

---

## 5. novelty 판단

**주장할 수 있는 것 (현재 검색 범위에서 선행 연구를 찾지 못함)**
1. **여러 문서 중 어느 문서를 인용하는가(source selection)의 메커니즘.**
   - van Dort & Heuss는 인용 여부만, FACTUM은 맞고 틀림만 봅니다.
   - v4는 정답 문서를 구성 단계에서 정해 두어, MIS와 FAB를 **규칙으로 라벨링**합니다(judge에 의존하지 않음).
2. **reader와 mover의 분리.**
   - attention이 출처를 가장 잘 추적하는 head는 인용 출력에 인과적이지 않습니다. 이 head를 steering하면 반대로 움직입니다.
   - 인용을 실제로 옮기는 head는 따로 있습니다.
   - retrieval head와 QRHead 계열의 "보는 head가 쓰는 head"라는 암묵적 가정에 반하는 결과입니다.
3. **MIS와 FAB를 head 수준에서 나눔:** D(인용한 문서를 보는 비중)와 comp(인용하지 않은 문서 중 최대 비중).
4. **gold 없는 내부 교정 루프:** reader로 감지하고 대상을 정한 뒤 mover를 steering합니다. 인용 정확도 0.928 → 0.963, C 99% 유지. train에서 고른 head가 test로 일반화됩니다.

**약점과 리뷰어가 짚을 만한 점**
- **같은 모델, 같은 PopQA, 같은 도구를 쓴 선행 연구가 2026년 6월에 나왔습니다.** 제목이나 서론에서 "인용 여부"가 아니라 "출처 선택"과 "오류 유형"이라는 점을 분명히 해야 합니다.
- **steering head 선택 방식이 PASTA profiling과 비슷합니다.** 방법 자체를 새롭다고 주장하기보다, 대상을 내부 reader가 정한다는 점과 reader와 mover가 다르다는 발견에 무게를 두는 것이 안전합니다.
- **감지 기준선이 부족합니다.** FACTUM, Lookback Lens, QRHead, AT2를 v4에서 돌려 비교하는 것이 거의 필수입니다.
- 모델 1개, 데이터 1개입니다. van Dort도 이 점을 약점으로 적었습니다. HotpotQA나 NQ로 재구성하고, 다른 모델(Qwen 등)에서도 확인해야 합니다.
- FAB는 이 교정 방식으로 해결되지 않습니다. FAB 부분은 ReDeEP, CoDA 계열과의 관계를 정리해야 합니다.

## 출처
- https://arxiv.org/html/2606.28358v1
- https://arxiv.org/html/2601.05866
- https://arxiv.org/html/2607.09349 , https://neurips.cc/virtual/2026/poster/152927
- https://arxiv.org/abs/2404.15574
- https://arxiv.org/abs/2506.09944
- https://arxiv.org/abs/2410.11414
- https://aclanthology.org/2026.findings-acl.576/
- https://arxiv.org/pdf/2407.07071v2
- https://arxiv.org/html/2505.16415
- https://arxiv.org/pdf/2406.11497
- https://arxiv.org/pdf/2410.02707
- https://arxiv.org/pdf/2311.02262
- https://arxiv.org/abs/2409.10790
- https://arxiv.org/html/2601.04131v1
- https://arxiv.org/html/2409.00729v2
- https://arxiv.org/abs/2504.13752
- https://arxiv.org/abs/2406.13663
- https://www.alphaxiv.org/abs/2504.15629
