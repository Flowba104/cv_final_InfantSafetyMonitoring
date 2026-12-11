# METRICS — 성능 지표 정의

구현: `src/ism/metrics/` · 검증: `tests/test_metrics.py` (손으로 계산한 정답과 비교)
> 모든 수치는 기술 검증용이다. 의학적 진단 성능을 뜻하지 않는다.

## 1. 호흡수 (Respiratory Rate, bpm) — `rate_errors`
윈도우(기본 30초, 1초 간격)마다 예측 RR p와 GT RR g를 비교한다.

**AIR GT 호흡수 (D012) — `windowed_rates_from_events`**
- 창 안 impulse 프레임 번호 f₁<…<f_k 에 대해 `RR_gt = 60·fps / mean(diff(f)) = 60·fps·(k−1)/(f_k−f₁)`
- 창 안 impulse가 **2개 미만이면 NaN** → `rate_errors`의 n_windows에서 빠진다 (GT가 없는 창)
- 창 범위 start ≤ f < start+win, 창 위치는 `windowed_rates`와 동일 (예측과 같은 창)
- 기각한 대안: 창 안 impulse 개수 × 60/창 길이 → 30 s 창에서 숨 1개 = 2 bpm 단위로 양자화(±2 bpm 오차가 GT에 섞임)
- GT가 파형만 있으면 `windowed_rates`(FFT 피크)로 RR 라벨을 만든다

| 지표 | 정의 | 해석 |
|---|---|---|
| MAE | mean\|p−g\| | **주 지표.** 평균적으로 몇 bpm 틀리는지 |
| RMSE | √mean(p−g)² | 큰 오차에 민감. MAE보다 훨씬 크면 가끔 크게 틀린다는 뜻 |
| MAPE | mean\|p−g\|/g ×100 | 아이마다 RR이 다를 때 상대 오차로 비교 |
| Bias | mean(p−g) | 계통 오차 (+면 과대추정) |
| Pearson r | corr(p, g) | 변화 추세를 따라가는지. 오차와는 별개 |
| Acc@k | \|p−g\|≤k 비율 (k=1,3,5) | "3bpm 이내 맞춘 비율 87%"처럼 설명하기 쉬움 |
| Coverage | 추정 성공 윈도우 비율 | 추정 실패(NaN)를 빼고 MAE만 좋게 보이는 걸 방지 |
| Bland-Altman | bias ± 1.96·SD (LoA) | 측정법 일치도 분석의 표준 그래프 |

### 숨 단위 매칭 — `breath_matching`
RR이 맞아도 숨 하나하나의 시점은 틀릴 수 있다. 예측 숨 시점(피크 등)과 GT impulse 시점을 |Δt| ≤ tol 안에서 1:1로 짝짓는다 (가까운 쌍부터 greedy).

| 지표 | 정의 | 해석 |
|---|---|---|
| Precision / Recall / F1 | TP = 매칭 수, FP = 남은 예측, FN = 남은 GT | Recall이 낮으면 숨을 놓침, Precision이 낮으면 잡음 피크를 숨으로 셈 |
| mean\|Δt\| | 매칭된 쌍의 평균 시간 오차(s) | 숨 시점 정확도 |
| mean Δt | pred − gt 평균 (s) | 계통 지연 (+면 예측이 늦음) |
- tol_s 기본 0.5 s = 영유아 RR 상한 60 bpm(간격 1 s)의 절반. 그래서 한 예측이 이웃한 GT 두 개에 동시에 가까울 수 없다
- 예측 쪽 숨 시점이 있는 방식(피크 간격 방식, #13 (B))에서만 계산한다

## 2. 호흡 파형 — `waveform_correlation`, `spectral_snr_db`
| 지표 | 정의 | 해석 |
|---|---|---|
| max\|r\| | ±max_lag 범위에서 정규화 상호상관 최대값 | 파형 모양이 닮았는지. 움직임 신호는 부호가 뒤집힐 수 있어 절댓값 사용 |
| lag | 최대 상관일 때의 지연(초) | 처리 지연이나 동기화 문제 진단 |
| SNR (dB) | (f₀±0.05Hz + 2f₀±0.05Hz 파워) / 대역 내 나머지 파워 | 신호 품질. ROI·필터 비교에 유용. rPPG 문헌의 SNR 정의를 따름 |

## 3. 검출 — `iou`, `precision_recall_f1`, `average_precision`, `map_coco`, `count_errors`
| 지표 | 정의 |
|---|---|
| IoU | 교집합/합집합 넓이 |
| P / R / F1 | IoU ≥ 0.5로 매칭(높은 score부터 greedy, GT 하나당 매칭 1번) |
| AP50 | PR 곡선 아래 면적 (all-point interpolation, VOC2010+) |
| mAP@[.5:.95] | IoU 0.5~0.95 (0.05 간격) AP 평균 (COCO 방식) |
| 인원 수 MAE / 과소계수 비율 | 프레임별 검출 수 vs 실제 아이 수. 다인원 낮잠 시나리오에서 "안 보이는 아이" 감지 |

## 4. 추적 (단일 객체, OTB 방식) — `tracking_metrics`
| 지표 | 정의 |
|---|---|
| Success AUC | IoU 임계값 0~1에 대한 성공률 곡선 아래 면적 |
| Success@0.5 | IoU>0.5 프레임 비율 |
| Precision@20px | 중심 오차 ≤ 20px 프레임 비율 |
| Lost ratio | 추적기가 대상을 놓친(None) 프레임 비율 |
| Failure count | 성공→실패로 넘어간 횟수 (재검출 필요 횟수) |

## 5. 자세 추정 — `keypoint_metrics`
| 지표 | 정의 |
|---|---|
| PCK@α | 관절 오차 ≤ α × 기준길이(기본: GT 관절 bbox 대각선) 비율 |
| MPJPE | 평균 관절 위치 오차 (px) |
| 관절별 PCK | 성인 모델이 영유아의 어느 관절에서 약한지 확인 |

## 6. 이상 경보 — `frame_metrics`, `event_metrics`
모니터링은 "사건을 놓치지 않는 것"과 "헛경보가 적은 것"이 둘 다 중요하다.

| 지표 | 정의 | 왜 필요한가 |
|---|---|---|
| Frame P/R/F1/Specificity | 프레임 단위 혼동행렬 | 기본 분류 성능 |
| Event recall | GT 사건 중 경보가 한 번이라도 울린 비율 | **놓친 위험 사건 수** |
| Event precision | 경보 구간 중 실제 사건과 겹친 비율 | |
| 시간당 오경보 | 오경보 수 / 영상 시간(h) | 보호자 피로도. 실사용성의 핵심 |
| 감지 지연 | 사건 시작 → 첫 경보까지 시간 (mean/median/max) | 늦은 경보는 의미 없음 |
| tolerance_s | 경계 허용 오차 | 라벨 경계의 애매함을 흡수 |
| (사례 목록)  | 위와 같은 규칙으로 사건마다 detected / missed / false_alarm, 구간, 지연을 나열 | 사례별 원인 분석 (앱 Alert Cases 탭) |

> AIR-400에는 이상 상황 GT가 없다. 경보 지표를 쓰려면 소량을 직접 라벨링하거나(방법을 DATASET.md에 기록), 합성 시나리오(예: 영상 일부 구간을 정지 프레임으로 대체해서 "무동작" 만들기)를 쓰고 그 사실을 보고서에 명시한다.

## 7. 처리 속도 — `LatencyRecorder`, `summarize_latency`
| 지표 | 정의 |
|---|---|
| Throughput FPS | 1000 / 평균 처리시간(ms) |
| p50 / p95 / p99 지연 | 프레임 처리시간 분위수. 실시간성은 평균보다 p95로 판단 |
| Realtime factor | throughput / 입력 FPS. 1 이상이면 실시간 처리 가능 |

## 8. ROI 검출 — exp001 (`experiments/exp001_roi_detection.py`)
| 지표 | 정의 | 해석 |
|---|---|---|
| body / face 검출률 | 검출 시점(1초에 1번) 중 body(person) / face가 conf 기준 이상으로 나온 비율 | 검출기 자체의 실패. 클립별, IR/RGB별 |
| 평균 conf | 검출된 시점의 conf 평균 | |
| box 떨림 (px) | 검출 시점 body box 중심의 표준편차 √(σx²+σy²), 원본 1920x1080 기준. raw(검출 그대로)와 smooth(평활화 후) | 크면 ROI가 흔들려 가짜 움직임이 생김 |
| **ROI 성공률** | 육안 검수에서 ok인 클립 비율 = ok 수 / 검수한 클립 수 | **주 지표.** 검출률이 높아도 box가 엉뚱하면 실패 |
- **육안 검수 기준** (`outputs/logs/step3_roi_review.csv`, 사람이 프레임 그리드 `overlay_step3_grid_*.png`를 보고 판정. Claude는 프레임 이미지를 보지 않는다):
  - ok: 처음·중간·끝 3프레임 모두에서 torso box가 아기의 가슴·배 위에 있고, 머리·다리·배경을 대부분 포함하지 않음
  - ng: 한 프레임이라도 torso가 아기 밖(배경·다른 사람·이불만)에 있거나, 머리나 다리가 절반 이상
  - note: 실패 이유 (예: 얼굴 오검출, 몸 일부만 검출, 어른 손)
- 검수자 1명이므로 일치도는 보고하지 않는다. 판정 기준은 위 문장으로 고정하고 결과와 함께 적는다

## 집계 규칙
- **피험자 단위로 먼저 평균**을 낸 뒤 전체 평균 ± 표준편차를 낸다
- 개발용과 평가용 피험자를 분리한다 (같은 아이가 양쪽에 들어가지 않게)
- 결과 저장: `save_metrics(exp_id, metrics, params)` → `outputs/metrics/<id>.json`, `summary.csv`
