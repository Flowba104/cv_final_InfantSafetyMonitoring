# EXPERIMENTS

번호 순서대로 추가한다. 실패한 실험도 기록한다. 형식은 `.claude/skills/run-experiment/SKILL.md` 참고.
수치 원본: `outputs/metrics/<exp_id>.json`, 비교: `outputs/metrics/summary.csv`
**기기** 컬럼: 실행한 기기를 `<이름>-<GPU>`로 적는다 (예: `laptop-MX250`, `desktop-RTX2070`). 처리 속도(ms/frame, FPS)는 기기가 같은 것끼리만 비교한다

| ID | 날짜 | 기기 | 제목 | 주 지표 | 결과 | 상태 |
|---|---|---|---|---|---|---|
| exp000 | 2026-12-11 | laptop-MX250 | Farneback 해상도별 속도 | ms/frame, RTF | 480x270 33~35 ms (RTF 2.0~2.9), 960x540 125 ms (RTF 0.54~0.80) | 완료 |
| step2-gt | 2026-12-11 | laptop-MX250 | AIR-125 dev GT 분석 (데이터 분석, 알고리즘 실험 아님) | RR 분포, 긴 간격 | RR 17.5~42.7, <15 bpm 0%, >5 s 간격 3 | 완료 |
| exp001 | 2026-12-11 | laptop-MX250 | ROI 검출 (YOLOv8m body + yolov8n-face) 99클립 | 검출률, jitter | body 98.5%, face 64.4% (IR 56% / RGB 89%), jitter 10.7→5.2 px | 완료 (육안 검수 미실시) |

---

### exp000 — Farneback 처리 해상도별 속도 (2026-12-11)
- 질문: 1080p / 960x540 / 480x270 / 240x135에서 Farneback이 입력 fps를 실시간으로 따라가는가 (D013 후보)
- 데이터: air125/S01/001 (RGB 15 fps), S02/008 (IR 10 fps), 각 120프레임 (미리 디코딩, 디코딩 시간 별도)
- 기기: **laptop-MX250** (Intel CPU, OpenCV 5.1.0 CPU 경로, cv2 스레드 기본값). GPU는 쓰지 않음
- 조건: resize(INTER_AREA) → gray → `calcOpticalFlowFarneback(pyr 0.5, levels 3, winsize 15, iter 3, poly 5/1.2)`, warmup 5
- 결과 (`outputs/metrics/exp000_flow_resolution_speed.json`):

  | 해상도 | RGB ms (p95) | RGB RTF | IR ms (p95) | IR RTF |
  |---|---|---|---|---|
  | 1920x1080 | 725 (879) | 0.09 | 575 (750) | 0.17 |
  | 960x540 | 125 (147) | 0.54 | 126 (150) | 0.80 |
  | 480x270 | 33 (39) | 2.04 | 35 (41) | 2.86 |
  | 240x135 | 10 (11) | 6.90 | 12 (13) | 8.71 |
  - 1080p 디코딩 5.5~6.7 ms/frame (디코딩 포함 RTF는 json의 `_rtf_with_decode`)
- 해석: 처리 시간이 픽셀 수에 거의 비례 (해상도 절반 → 약 1/4). 노트북에서 실시간은 480x270 이하만 가능. 960x540은 오프라인 평가용
- 다음 단계: Step 4(#13)에서 480x270 vs 960x540 정확도 비교 → D013 확정. 데스크톱 수치는 같은 스크립트로 별도 행에 기록

### step2-gt — AIR-125 dev GT 분석 (2026-12-11)
- 질문: impulse의 의미, D012 GT RR 분포, 15 bpm 미만 비율, 긴 호흡 간격(> 3/4/5 s) 빈도
- 데이터: air125 S01~S05, 99클립 (IR 74 / RGB 25), 30 s 창 / 1 s 간격 3039창
- 기기: laptop-MX250 (속도와 무관한 분석)
- 결과 (`outputs/metrics/step2_gt_stats.json`, `outputs/figures/sig_step2_gt_{rr_hist,intervals,impulse_resp}.png`):

  | | 전체 | IR | RGB |
  |---|---|---|---|
  | 창 RR min / 중앙 / max (bpm) | 17.5 / 23.4 / 42.7 | 17.5 / 23.3 / 42.7 | 19.7 / 23.7 / 32.8 |
  | 15 bpm 미만 창 | 0% | 0% | 0% |
  | 간격 > 3 s | 217 (9.5%, 58클립) | 162 | 55 |
  | 간격 > 4 s | 12 (0.53%, 11클립) | 11 | 1 |
  | 간격 > 5 s | 3 (0.13%, 3클립) | 3 | 0 |
  | 개수 방식과 차이 \|Δ\| 평균 / 최대 | 0.67 / 4.82 bpm | 0.69 / 4.82 | 0.60 / 2.34 |
  - 피험자 평균: 창 RR 중앙값 23.7 ± 2.8 bpm (S01 20.0, S02 22.8, S03 23.4, S04 27.5, S05 24.9)
  - impulse: 내부 2375/2375가 `respiration` 극대, `respiration` = impulse × 고정 커널 (D014)
  - 가장 긴 간격: S04/010 6.7 s, S04/015 6.7 s, S02/010 5.2 s
- 해석: 30 s 창 RR은 긴 간격을 평균으로 지운다 (6.7 s 간격이 있는 클립도 15 bpm 미만 창 0). 3 s 기준은 RR이 낮은 S01(중앙 20 bpm = 3 s 간격)에서 정상 호흡까지 세므로 "긴 간격" 기준은 4~5 s가 적절
- 이상 사례: 없음 (NaN 창 0)
- 다음 단계: 예측 쪽 숨 시점 → `breath_matching`, (B) 피크 간격 방식 (#13)

### exp001 — ROI 검출 dev+test 99클립 (2026-12-11)
- 질문: 공식 COCO YOLOv8m(person)과 yolov8n-face로 AIR-125 영유아 몸·얼굴을 얼마나 안정적으로 찾는가. torso/official/bg ROI가 만들어지는가
- 데이터: air125 S01~S05 99클립 (S05는 test지만 검출 파라미터는 공식 코드 값 그대로라 튜닝 없음, D018)
- 기기: laptop-MX250 (CPU torch, 배터리 → 15:00 이후 AC)
- 조건: D015~D017. 1 s마다 검출(body conf 0.25, face conf 0.5 + 4방향 회전), median 5 + 선형 보간
- 결과 (`outputs/metrics/step3_roi_stats.json`, `exp001_roi_detection.json`):

  | | 전체 | IR (74) | RGB (25) |
  |---|---|---|---|
  | body 검출률 평균 | 98.5% | 98.2% | 99.3% |
  | face 검출률 평균 | 64.4% | 56.0% | 89.2% |
  | face < 50% 클립 | 35 | 33 | 2 |
  | torso fallback(가운데 50%) 프레임 비율 | 19.2% | 25.7% | 0% |
  | 검출 box jitter 중앙값 (원시 → 평활) | 10.7 → 5.2 px | 10.2 → 5.0 | 23.3 → 5.6 |
  | bg_ok (몸 밖에 배경 box) | 74/99 | 54/74 | 20/25 |
  - 피험자별 face 검출률: S01 97%, S02 37%, S03 47%, S04 50%, S05 86%. body < 90% 클립은 S02/006~010 5개뿐
  - 검출 1회(body + face×4) 중앙값 0.91 s, p95 1.38 s (최댓값 938 s는 노트북 절전 구간이라 제외)
- 해석: 몸은 공식 COCO 모델로도 거의 항상 잡힌다. 얼굴은 IR에서 절반 정도만 잡혀 torso 규칙이 자주 fallback으로 간다 → torso와 몸 전체의 차이가 IR에서 작아질 수 있음 (exp002에서 확인)
- **육안 검수는 미실시** (마감, 사용자 결정). 15개 샘플(`scripts/make_roi_review.py`, `overlay_step3_grid_sample15.png`)은 만들었지만 확인하지 않음 → ROI 품질은 검출률·jitter 수치로만 판단
- 다음 단계: ROI crop flow → 호흡수 실험 (exp002~005)
