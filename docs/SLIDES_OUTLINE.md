# 발표 슬라이드 목차 (초안)

영상 기반 영유아 호흡 움직임 모니터링 · 한동대 Computer Vision 기말 프로젝트
> 발표 약 10~12분 기준 14장. 그림은 `outputs/figures/sig_*`(신호·통계 그래프)만 쓴다. **영상 프레임·아기 얼굴은 넣지 않는다** (데이터 이용 조건). 파이프라인 그림은 도식으로 새로 그린다.
> 수치는 `docs/REPORT.md`와 `outputs/metrics/*.json`이 원본이다.

| # | 제목 | 내용 (한 장에 메시지 하나) | 그림·자료 |
|---|---|---|---|
| 1 | 표지 | 제목, 이름, "학술·기술 검증용 프로토타입, 의료기기 아님" | — |
| 2 | 왜 영상으로 호흡을 보나 | 접촉 센서의 불편 vs 이미 있는 베이비 모니터. 목표: 영상 → 호흡수 + "숨 간격 > 4 s" 표시 | 도식 |
| 3 | 데이터: AIR-125 | 실제 가정 영상 99클립(IR 74 / RGB 25), 60 s, GT = 숨 시점 impulse. dev S01~S04 / test S05 | `sig_step2_gt_rr_hist.png` |
| 4 | GT 호흡수는 어떻게 정의했나 | impulse 간격 기반(D012), 개수 방식은 2 bpm 양자화로 기각 | `sig_step2_gt_intervals.png` |
| 5 | 데이터의 함정: 2 s 주기 압축 잡음 | 60/99 클립, 0.5 Hz 빗살 → 30 bpm 오인 위험. 그래서 배경 보정을 실험 | `sig_step2_sync_S02_008.png` |
| 6 | 파이프라인 | 검출(YOLO) → ROI → crop flow(Farneback) → PCA → 변위 → 대역통과 → FFT/피크 → 경보 | 도식 (REPORT 3.1) |
| 7 | 강의 토픽 ↔ 구현 | 색공간·피라미드·median·YOLO/NMS·기하·Optical flow·PCA·FFT·필터·배경 모델링 | REPORT 3.2 표 |
| 8 | ROI 검출 결과 | body 98.5%, face 64% (IR 56%), jitter 10.7→5.2 px, 육안 검수 미실시 | exp001 표 |
| 9 | 발견: flow는 속도다 (D019) | 속도 신호 → 2차 고조파 → 호흡수 2배. 누적합(변위)으로 dev MAE 7.5 → 2.1 | 전후 비교 (DECISIONS D019 수치) |
| 10 | 실험 4개 (dev) | torso 2.35 < official 2.97 < body 3.33 / bg 효과 없음 / FFT 2.35 < 피크 3.32 / 30 s 2.35 < 20 s 2.59 < 10 s 3.04 → torso·bg off·FFT·30 s | `sig_step4_experiments.png` |
| 11 | test S05 결과 | MAE 0.77 bpm, Acc@3 94.9% (IR 0.44 / RGB 1.15), Bland–Altman bias −0.12 [−2.67, 2.44]. 아기 1명이라는 단서 | `sig_step4_test_bland_altman.png`, `sig_step4_test_example.png` |
| 12 | 긴 숨 간격 경보 | dev recall 3/12, 오경보 36/h, test 오경보 12.6/h → 실용 수준 아님, 피크 민감도는 두 오류를 맞바꿀 뿐 | `sig_step5_alarm_timeline_dev.png` |
| 13 | 실패 분석과 한계 | 단일 원인 없음(상관 ρ 절댓값 ≤ 0.21), 숨 위상 부호 문제 21/34클립, test 1명, GT 진폭 없음, 육안 검수 미실시 | `sig_step5_failure.png` |
| 14 | 데모와 정리 | Streamlit 3탭(모니터·분석·실험 결과) 시연, 배운 점, 다음 단계(AIR-400, 960x540, 자세 추정) | 앱 화면 (프레임 표시 끔) |

## 발표 메모
- 데모는 **프레임 표시 체크박스를 끈 상태**로 한다 (신호·수치만)
- "진단", "무호흡 감지"라는 말을 쓰지 않는다 → "호흡 움직임 신호 약화 의심", "긴 숨 간격 표시"
- 예상 질문: 왜 딥러닝 호흡 모델(AIR-400 논문 모델)을 쓰지 않았나 → 고전 CV 파이프라인을 직접 구현하고 원리를 검증하는 것이 목적, CPU 제약. 논문 모델과의 수치 비교는 하지 않음 (평가 조건이 다름)
