---
name: evaluate-metrics
description: 호흡수 추정, 검출, 추적, 자세 추정, 이상 경보, 처리 속도의 성능을 평가하거나 실험 간 비교표·그래프를 만들 때 사용. ism.metrics 함수만 쓰고 지표를 새로 구현하지 않는다.
---

# 성능 평가

지표 정의와 해석은 `docs/METRICS.md`에 있다. 구현은 `src/ism/metrics/`에 있으며 `tests/test_metrics.py`로 검증되어 있다.

## 과제별 기본 지표
| 과제 | 함수 | 주 지표 | 보조 지표 |
|---|---|---|---|
| 호흡수 | `rate_errors`, `windowed_rates` | MAE (bpm) | RMSE, Pearson r, ±3bpm 이내 비율, coverage, Bland-Altman |
| 호흡 파형 | `waveform_correlation`, `spectral_snr_db` | 최대 \|r\| | lag, SNR (dB) |
| 검출 | `precision_recall_f1`, `map_coco`, `count_errors` | AP50 | mAP@.5:.95, P/R/F1, 인원 수 MAE |
| 추적 | `tracking_metrics` | Success AUC | precision@20px, lost ratio, failure count |
| 자세 | `keypoint_metrics` | PCK@0.1 | MPJPE, 관절별 PCK |
| 이상 경보 | `event_metrics`, `frame_metrics` | event recall | 시간당 오경보, 감지 지연, frame F1 |
| 속도 | `LatencyRecorder` | throughput FPS | p95 지연, realtime_factor |

## 절차
1. **GT가 있는지 먼저 확인.** AIR-400에는 호흡 GT만 있다. 검출, 자세, 경보 GT가 없다면:
   - 소량을 직접 라벨링하거나 (그 경우 라벨링 방법을 DATASET.md에 기록)
   - 정성 평가로 명시한다. 정량 수치를 지어내지 않는다
2. 평가는 **피험자 단위**로 집계한 뒤 전체 평균 ± 표준편차를 낸다 (영상 수가 많은 아이에게 결과가 치우치지 않게)
3. RR 비교: GT 파형 → `windowed_rates`로 예측과 **같은 윈도우·스텝**의 RR 라벨을 만든다
4. 결과는 `save_metrics`로 저장 → `outputs/metrics/summary.csv`에서 실험끼리 비교
5. 시각화 (`outputs/figures/`):
   - 예측 RR vs GT RR 시계열, 산점도 (y=x 선 포함), Bland-Altman plot
   - 피험자별 MAE 막대그래프
   - 경보: GT 구간과 경보 구간을 나란히 그린 타임라인
6. 해석에는 반드시 넣는다: 어떤 조건(IR/RGB, 자세, 이불)에서 오차가 큰지, 그리고 이 수치가 의학적 성능을 뜻하지 않는다는 점

## 새 지표가 필요하면
`src/ism/metrics/`에 함수 추가 → 손으로 계산한 정답 테스트를 `tests/test_metrics.py`에 추가 → `docs/METRICS.md` 갱신.
