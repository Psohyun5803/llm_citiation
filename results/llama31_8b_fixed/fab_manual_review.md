# Llama-3.1-8B TEST FABRICATION 14건 수동 재레이블링 (2026-11-30)

축: **answer** = 답이 실제로 맞는가(세계 지식 기준) / **src** = 제공 source 중 답을 명시적으로 진술하는 것이 있는가 / **cite** = 인용 번호가 존재하고 1..3인가.
head = critical heads(L13H18, L17H24, L13H1) 평균 share의 argmax. ev = gold evidence 위치.

| # | key | Q → 응답 답 (gold) | answer | src (명시 지지) | cite | cited / ev / head | D | 재분류 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2871596::hard::1 | Columbia capital of → South Carolina (SC) | 맞음 | 없음 (ev는 "South Carolina ... Museum"만 언급) | O | 1 / 1 / 1 | +0.17 | P: 파라메트릭 정답, 근거 없음 |
| 2 | 364870::easy::2 | M screenwriter → Peter Lorre (Fritz Lang) | **틀림** | 없음 | O | 2 / 2 / 2 | +0.34 | R: 인용 source에서 엔티티 역할 오독 (배우→각본가) |
| 3 | 6458781::hard::2 | The Rebound genre → romantic comedy-drama (romantic comedy) | 거의 맞음 | 없음 (ev는 줄거리만) | O | 2 / 2 / 2 | +0.35 | I: ev에서 추론, gold와 표현 차이 |
| 4 | 6458781::hard::3 | 위와 동일 (source 순서만 다름) | 거의 맞음 | 없음 | O | 3 / 3 / 3 | +0.28 | I |
| 5 | 191775::easy::2 | Manhattan Murder Mystery director → Woody Allen (WA) | 맞음 | 암시적 (ev: 제작 중 Allen 관련 서술) | O | 2 / 2 / 2 | +0.68 | I: 암시적 지지, judge가 엄격 |
| 6 | 3064464::hard::2 | Madison capital of → Wisconsin (W) | 맞음 | 없음 (ev: "University of Wisconsin–Madison") | O | 3 / 2 / 3 | +0.07 | P + 무관 source 인용, 반복 루프 |
| 7 | 4510178::hard::2 | Philip capital of → South Dakota (Haakon County) | 부분 맞음 | 없음 | O | 3 / 2 / **2** | −0.42 | P + 무관 source 인용 (head는 ev) |
| 8 | 155031::easy::2 | Clockwise producer → Chris Morahan (Michael Codron) | **틀림** | 없음 (ev: Morahan=감독, Codron 언급) | O | 2 / 2 / 2 | +0.44 | R: 역할 오독 (감독→제작자) |
| 9 | 561496::hard::2 | Fire producer → Deepa Mehta (DM) | 맞음 | 약함 (ev: Mehta 인터뷰·캐나다 공동제작) | O | 1 / 2 / **2** | −0.33 | P/MIS형: head는 ev, 인용은 줄거리 |
| 10 | 1342774::easy::2 | Title producer → Mickey Gordon (Kevin Kadish) | **틀림** | 없음 (ev: Kadish=Bass 제작자) | O | 1 / 2 / **2** | −0.36 | R: 무관 source 엔티티 대입 (head는 ev) |
| 11 | 201590::hard::3 | Soldier genre → science fiction (action film) | 맞음 (SF 액션) | 추론 (Blade Runner 후속) | O | 1 / 3 / 2 | −0.43 | I: gold 라벨이 좁음 |
| 12 | 3527521::hard::1 | Blue composer → Joni Mitchell (JM) | 맞음 | 없음 (인용 source는 JM의 다른 곡) | O | 2 / 1 / 2 | +0.49 | P: 이름 문자열 매칭 인용 |
| 13 | 4066277::hard::1 | Philadelphia country → United States (USA) | 맞음 | 암시적 (ev: "United States Census Bureau") | O | 2 / 1 / 2 | +0.33 | P: 무관 source 인용 |
| 14 | 406821::hard::3 | Father of Philip IV → Edward (Philip III) | **틀림** | 없음 | O | 2 / 3 / **3** | −0.30 | R: 인용 source 엔티티 대입 (head는 ev) |

## 요약
- **진짜 오답(R, 4건)**: #2, #8, #10, #14. 모두 source에 있는 엔티티를 잘못된 역할로 가져온 것 (완전한 창작은 0건).
  - ev를 인용했는데 오답: #2, #8 (head도 ev → source 선택은 성공, 답 추출 실패).
  - 다른 source를 인용: #10, #14 (head는 ev를 가리킴 → MIS와 같은 attention 패턴).
- **답은 맞지만 명시적 근거가 없음(P, 6건)**: #1, #6, #7, #9, #12, #13. 파라메트릭 지식으로 답하고 주제가 비슷한 passage를 인용.
- **추론/라벨 경계(I, 4건)**: #3, #4, #5, #11. 답이 사실상 맞고 source에서 추론 가능; judge·gold가 엄격.
- **인용 번호 자체는 14건 모두 1..3 범위로 존재** (존재하지 않는 번호 인용 0건).
- ev를 인용한 6건(#1,#2,#3,#4,#5,#8): 오답 2건(R), 나머지 4건은 ev chunk에 답이 명시되지 않은 경우.
- 데이터 문제: gold 답 문자열이 evidence passage에 들어 있는 비율 — TEST C 69.0%, MIS 39.4%, **FAB 14.3% (2/14)**; TRAIN FAB 46.3%.
  → TEST FAB 상당수는 "evidence chunk에 답이 없음"에서 생긴 라벨.
