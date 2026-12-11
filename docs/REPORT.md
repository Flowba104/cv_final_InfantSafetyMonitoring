# 영상 기반 영유아 호흡 움직임 모니터링 — 기말 프로젝트 보고서 (초안)

한동대학교 Computer Vision 기말 프로젝트 · 2026-12-11
> **학술·기술 검증용 프로토타입이며 의료기기가 아니다.** 질식·무호흡을 진단하지 않는다. 이 보고서의 "경보"는 "호흡 움직임 신호 약화 의심" 표시다.
> 그림은 모두 신호·통계 그래프(`outputs/figures/sig_*`)이며 영상 프레임은 넣지 않았다 (데이터 이용 조건, `docs/DATASET.md`).

## 요약
- 천장 베이비 모니터 영상(AIR-125, 99클립)에서 **YOLO로 몸·얼굴 검출 → 가슴·배(torso) ROI → ROI crop Farneback optical flow → PCA·누적합 → 대역통과 → FFT** 로 호흡수를 추정했다
- dev(S01~S04, 80클립)에서 실험 4개로 설정을 고른 결과: **torso ROI, 배경 보정 없음, FFT, 30 s 창** (피험자 평균 MAE 2.35 ± 0.92 bpm)
- **5명 교차검증 (leave-one-subject-out, exp007): 빠진 아기 1명의 MAE 2.04 ± 1.06 bpm, 3 bpm 이내 78.5 ± 14.7%** (아기별 0.77~3.72). 5번 모두 남은 4명이 같은 설정(torso·변위·FFT·30 s)을 골랐다
  - 처음 정한 test(S05, 19클립) 1회 평가는 MAE 0.77 bpm, 3 bpm 이내 94.9% (IR 0.44 / RGB 1.15)로, 5명 중 가장 쉬운 아기였다
- 핵심 발견: optical flow는 **속도**라서 그대로 FFT하면 호흡수의 2배(2차 고조파)를 고른다. 누적합(변위)으로 바꾸자 dev MAE가 7.5 → 2.1 bpm (D019)
- "숨 간격 > 4 s" 경보는 **dev 사건 recall 25%, 오경보 36회/시간으로 실용 수준이 아니다**. 숨 피크 검출이 부정확하고(F1 0.5), 21개 클립에서는 신호 부호 때문에 숨 위상이 반대로 잡혔다


## 1. 배경과 목표
- 수면 중 영유아의 호흡을 접촉 센서 없이 카메라로 지켜보는 것이 목표다. 접촉식 센서는 피부 자극·탈착 문제가 있고, 가정용 베이비 모니터 카메라는 이미 널리 쓰인다
- 이 프로젝트가 푸는 문제: **천장 쪽에 설치한 베이비 모니터 영상(IR/RGB) → 아기 몸통 영역의 미세한 움직임 → 호흡수(bpm)와 "숨 간격이 4 s를 넘는 구간" 표시**
- 질문
  1. 몸통 ROI를 어떻게 잡아야 호흡수가 가장 정확한가 (우리 torso 규칙 vs AIR-400 공식 방식 vs 몸 전체)
  2. 영상 압축이 만든 화면 전체 잡음을 배경 영역으로 빼면 좋아지는가
  3. 호흡수는 주파수(FFT)로 구하는 게 나은가, 숨 피크 간격으로 구하는 게 나은가
  4. 몇 초 창으로 봐야 하는가 (10 / 20 / 30 s)
  5. 숨 간격 > 4 s 경보를 사건 단위로 얼마나 잡고 얼마나 잘못 울리는가

## 2. 데이터
- **AIR-125** (Manne et al.; Song et al., WACV 2026의 공개 저장소): 실제 가정의 베이비 모니터 영상, 1920x1080, 60 s 클립
  - 사용 범위: 영상이 함께 배포된 S01~S05, **99클립** (IR 74 @10 fps, RGB 25 @15 fps). S06~S08은 유튜브 링크라 제외 (D008)
  - GT: HDF5 `impulse` = 숨 한 번마다 1인 프레임 마커. `respiration` 파형은 impulse에 고정 커널을 씌운 합성 파형이라 평가에 쓰지 않음 (D014)
  - **GT 호흡수 (D012)**: 창 안 impulse 프레임 f₁<…<f_k 에 대해 `RR = 60·fps·(k−1)/(f_k−f₁)` (창 안 숨이 2개 미만이면 NaN). "숨 개수 × 60/창" 방식은 30 s 창에서 2 bpm 단위로 양자화되어 기각
  - GT 분포 (99클립, 30 s 창): 17.5~42.7 bpm, 중앙 23.4. 숨 간격 > 4 s는 12번(11클립), 전부 S01~S04에 있음 (`sig_step2_gt_*.png`)
- **분할 (D018)**: 튜닝·선택 = **dev S01~S04 (80클립: IR 64 / RGB 16)**, 최종 평가 = **test S05 (19클립: IR 10 / RGB 9), 1회**. 피험자 단위 분리
  - 원래 계획(D009)은 AIR-400 확장분 275클립을 test로 쓰는 것이었으나 마감(2026-12-11 23:00)과 노트북 CPU 때문에 축소
- **영상 특성 (Step 2에서 발견, DATASET 한계)**
  - GOP 12프레임, 프레임 대부분이 직전과 거의 같은 저비트레이트 인코딩
  - **2 s 주기 화면 전체 스파이크** (강한 클립 60/99): 0.5 Hz = 30 bpm과 그 배수에 빗살 스펙트럼을 만든다. 30 bpm은 영유아 호흡 대역 안이라 그대로 두면 호흡수로 오인된다
- 이용 조건: 데이터 라이선스가 명시되어 있지 않아 비상업·재배포 금지·인용·프레임 미공개 조건으로 사용 (`docs/DATASET.md`)

## 3. 방법

### 3.1 파이프라인
```
MP4 (1920x1080)
 ├─ [검출, 1 s마다] YOLOv8m(person) 몸 box + yolov8n-face 얼굴 box(0/90/180/270° 회전 재검출) → NMS
 │     → 시간 median(5) + 선형 보간 → torso / official / body ROI, 배경 ROI(몸 밖, 클립 고정)
 ├─ [매 프레임] 480x270으로 축소(×0.25) → gray → body crop·배경 crop에서만 Farneback dense optical flow
 │     → ROI별 평균 flow (fx, fy)  … torso·official은 body flow 안에서 평균
 └─ [신호] PCA 첫 주성분(1D) → 누적합(변위, D019) → (선택) 배경 신호 최소제곱 빼기
       → Butterworth 대역통과 0.25~1.5 Hz (zero-phase) → 호흡수: FFT 피크 또는 숨 피크 간격 (창 10/20/30 s, 1 s 간격)
       → 숨 피크 → "숨 간격 > 4 s" 경보
```
- 계산은 캐시로 나눈다: ROI(`exp001`, 클립당 json) → 움직임(`extract_motion.py`, 클립당 npz) → 실험·앱은 캐시만 읽는다
- 데모: `streamlit run app/streamlit_app.py` (Live Monitor / Video / Analysis / Experiments / Alert Cases 탭)

### 3.2 강의 토픽과 구현 매핑
> 아래 토픽 이름은 일반적인 컴퓨터비전 강의 구성 기준으로 적었다. **실제 강의 주차·토픽 이름에 맞게 고쳐야 한다** (사용자 확인 필요).

| 강의 토픽 | 이 프로젝트에서 쓴 곳 | 코드 |
|---|---|---|
| 영상의 표현, 색공간 | IR/RGB 판별: HSV 채도 평균 < 28 → IR (D011). 처리 전 gray 변환 | `ism.io.air.detect_modality` |
| 샘플링·이미지 피라미드·보간 | 1080p → 480x270 `INTER_AREA` 축소 (속도 vs 정확도, exp000), Farneback 피라미드(levels 3, scale 0.5) | `ism.motion.flow` |
| 필터링 (median, smoothing) | 검출 box 좌표의 시간 median(5) + 선형 보간으로 jitter 10.7 → 5.2 px | `ism.detection.roi.smooth_track` |
| CNN 기반 객체 검출 (YOLO, IoU, NMS) | YOLOv8m COCO person으로 아기 몸, yolov8n-face로 얼굴, conf·NMS IoU 0.7, 회전 재검출 후 좌표 역변환 | `ism.detection.roi.detect_frame`, `rot_box_to_orig` |
| 기하 (좌표계, 박스 변환) | 얼굴→몸 방향으로 머리 방향 판단, 머리 제거 후 가슴·배 영역 (D017), 공식 ROI (D016) | `torso_roi`, `official_roi`, `background_roi` |
| 움직임 추정 (Optical Flow) | Farneback: 픽셀 주변을 2차 다항식으로 근사해 두 프레임 계수 차이로 변위를 구함. 밝기 항상성 가정. ROI crop에서만 계산해 속도 확보 | `roi_motion` |
| 차원 축소 (PCA) | (fx, fy) → 분산 최대 방향 1D 신호 (아기 누운 방향이 제각각) | `principal_signal` |
| 푸리에 변환·주파수 해석 | FFT 피크로 호흡수, 미분 = 주파수 영역 j2πf 곱 → 속도 신호의 고조파 강조 (D019), 2 s 잡음의 0.5 Hz 빗살 지표 | `estimate_rr`, `to_displacement`, `periodic_comb_ratio` |
| 디지털 필터 | Butterworth 2차 대역통과 + `sosfiltfilt`(zero-phase, 숨 시점 지연 없음) | `bandpass` |
| 배경 모델링·공통 성분 제거 | 몸 밖 배경 ROI의 움직임을 최소제곱 α로 빼기 (전역 압축 잡음 제거) | `subtract_reference` |
| 평가 (오차·일치도·사건 지표) | MAE/RMSE/Acc@3, Bland–Altman, 숨 매칭 F1, 사건 단위 recall·오경보/h | `ism.metrics` |

### 3.3 설계 결정 요약 (근거: `docs/DECISIONS.md`)
- **D015** 검출기: AIR-400 제공 가중치. body = Ultralytics 공식 COCO `yolov8m.pt`와 sha256 동일(영유아 전용 아님), person class만 사용. CPU torch
- **D016** AIR-400 공식 ROI(`_derive_chest_box`, 몸 짧은 변 정사각형을 얼굴 쪽 20% 이동)를 비교 기준선으로 그대로 구현 (참조 구현과 300건 일치 테스트)
- **D017** torso: 얼굴로 머리 방향을 판단 → 머리 제거 → 남은 길이의 목 쪽 60% × 폭 70%. 얼굴이 없으면 몸 가운데 50%. 배경: 몸 밖 가장 넓은 빈 곳, 클립 고정
- **D019** 호흡 신호 = flow 누적합(변위). flow(속도)를 그대로 쓰면 비대칭 숨 파형의 2차 고조파가 강조되어 FFT가 호흡수의 2배를 고른다
- 처리 해상도: 480x270 하나만 사용 (D013의 960x540 비교는 마감으로 생략, D020)

### 3.4 실험 설계
- 실험 4개(D018), **한 번에 변수 하나**, 앞 실험에서 고른 값을 다음 실험에 이어서 씀(좌표 하강)
  - 시작점: torso, bg off, FFT, 30 s
  - exp002 ROI 3종 → exp003 bg on/off → exp004 FFT/피크 간격 → exp005 창 10/20/30 s
- 선택 기준: **피험자 평균 MAE** (피험자별로 창을 모아 MAE → 4명 평균, 클립 수가 많은 피험자에 끌려가지 않게). 동률이면 Acc@3
- 보조 지표: Acc@3, coverage, 숨 매칭 F1(±0.5 s), IR/RGB별 MAE
- 경보(exp006): 숨 간격 > 4 s, 사건 단위 `event_metrics`(tolerance 2 s). GT 사건 = GT impulse에 같은 규칙
- test(S05): dev에서 고른 설정으로 **1회만** 평가
- **5명 교차검증 (exp007, LOSO)**: 아기 1명을 빼고 나머지 4명으로 실험 4개를 같은 좌표 하강으로 다시 돌려 설정을 고른 뒤, 빠진 1명을 평가. 5번 반복
  - 실험 4개: ROI 3종 / 적분(변위·속도) / FFT·피크 간격 / 창 10·20·30 s. 배경 보정은 exp003에서 효과가 없어 off로 고정
  - 보고: 아기별 test MAE·Acc@3·고른 설정, 5명 평균 ± 표준편차, IR/RGB 분리

## 5. 결과: ROI 검출 (exp001, 99클립)
| | 전체 | IR (74) | RGB (25) |
|---|---|---|---|
| 몸 검출률 | 98.5% | 98.2% | 99.3% |
| 얼굴 검출률 | 64.4% | 56.0% | 89.2% |
| torso fallback(얼굴 없음) 프레임 | 19.2% | 25.7% | 0% |
| box jitter 중앙값 (원시 → 평활) | 10.7 → 5.2 px | 10.2 → 5.0 | 23.3 → 5.6 |
- 영유아 전용이 아닌 COCO person 모델로도 몸은 거의 항상 찾는다. 얼굴은 IR에서 절반만 → torso 규칙이 자주 가운데 50%로 대체된다
- 검출 1회(몸 + 얼굴 4방향) 중앙 0.91 s (CPU). 1 s마다 검출 + 보간이라 프레임마다 검출하지 않는다
- **육안 검수는 미실시**: ROI 품질은 검출률·jitter로만 평가했다

## 6. 결과: 호흡수 실험 (dev S01~S04)
![experiments](../outputs/figures/sig_step4_experiments.png)

| 실험 | 비교 | 피험자 평균 MAE (bpm) | 선택 |
|---|---|---|---|
| (사전) 신호 정의 | flow 속도 / **누적합 변위** | 7.52 / **2.05** | 변위 (D019) |
| exp002 ROI | **torso** / official / body | **2.35** / 2.97 / 3.33 | torso |
| exp003 배경 보정 | **off** / on | **2.35** / 2.46 | off |
| exp004 방식 | **FFT** / 피크 간격 | **2.35** / 3.32 | FFT |
| exp005 창 | 10 / 20 / **30 s** | 3.04 / 2.59 / **2.35** | 30 s |

- **ROI**: 우리 torso 규칙이 AIR-400 공식 방식보다 낫다(2.35 vs 2.97). 차이는 S01(2.00 vs 4.35)과 S04(3.72 vs 4.30)에서 나온다. 공식 정사각형과 몸 전체 box는 머리·팔다리 움직임을 함께 담는다
- **배경 보정**: 효과 없음. 변위 신호에서 배경과의 회귀 계수 α 중앙값이 0.012로 공통 성분이 거의 없었다. 속도 신호 시절에는 2 s 압축 잡음(30 bpm) 오검출을 지웠지만, 누적합 + 대역통과로 바꾸면서 필요가 사라졌다
- **FFT vs 피크 간격**: FFT가 안정적이다. 숨 피크 검출 F1이 0.55에 그쳐 간격 기반 호흡수가 흔들린다
- **창 길이**: 길수록 좋다. 10 s 창은 주파수 분해능(0.1 Hz = 6 bpm)과 숨 개수(3~5개)가 부족하다. 대신 30 s 창은 호흡수 변화에 15 s 늦게 반응한다
- IR(2.65)이 RGB(1.81)보다 나쁘다. 피험자 S04(IR 25클립)가 모든 설정에서 가장 어렵다

## 7. 결과: 최종 test (S05, 1회)
![test](../outputs/figures/sig_step4_test_bland_altman.png)

| | 클립 | MAE | RMSE | Acc@3 | 숨 F1 |
|---|---|---|---|---|---|
| 전체 | 19 | **0.77** | 1.31 | **94.9%** | 0.45 |
| IR | 10 | 0.44 | 0.76 | 97.4% | 0.49 |
| RGB | 9 | 1.15 | 1.73 | 92.1% | 0.41 |
- Bland–Altman: bias −0.12 bpm, 95% 일치 한계 [−2.67, 2.44] bpm (겹치는 창이라 독립 표본 아님). 가장 나쁜 클립도 MAE 2.24
- dev보다 좋은 이유(추정): S05 IR 영상에는 2 s 압축 잡음이 없고(0/10), 얼굴 검출률 86%로 torso 규칙이 잘 작동했으며, GT 호흡수 범위(22~33 bpm)가 좁다. **아기 1명 결과이므로 일반화 성능으로 해석하지 않는다**

## 7.1 결과: 5명 교차검증 (exp007, leave-one-subject-out)
![loso](../outputs/figures/sig_step6_loso.png)

| 빠진 아기 (test) | 클립 (IR/RGB) | 고른 설정 (나머지 4명) | MAE | RMSE | bias | Acc@3 | IR MAE | RGB MAE |
|---|---|---|---|---|---|---|---|---|
| S01 | 21 (10/11) | torso·변위·FFT·30 s | 2.00 | 4.09 | +1.11 | 80.2% | 2.91 | 1.18 |
| S02 | 15 (10/5) | torso·변위·FFT·30 s | 1.82 | 2.84 | −0.24 | 79.4% | 1.13 | 3.20 |
| S03 | 19 (19/0) | torso·변위·FFT·30 s | 1.85 | 2.86 | −0.83 | 83.2% | 1.85 | – |
| S04 | 25 (25/0) | torso·변위·FFT·30 s | **3.72** | 5.20 | −2.56 | 54.7% | 3.72 | – |
| S05 | 19 (10/9) | torso·변위·FFT·30 s | **0.77** | 1.31 | −0.12 | 94.9% | 0.44 | 1.15 |
| **5명 평균 ± SD** | 99 | 5/5 같은 설정 | **2.04 ± 1.06** | | | **78.5 ± 14.7%** | 2.01 ± 1.32 (5명) | 1.84 ± 1.17 (3명) |

- 모든 창을 합친 MAE: 전체 2.15, **IR 2.35 (74클립, Acc@3 75.4%) / RGB 1.57 (25클립, Acc@3 81.5%)**. RGB 영상은 S01·S02·S05 세 명에게만 있다
- 설정 선택은 안정적이다. 어느 아기를 빼도 4개 실험 모두 같은 값을 골랐고, 학습 4명 기준 속도 신호는 변위보다 MAE가 2.6~3.5배 컸다 (5.3~8.0 vs 1.6~2.4)
- 성능은 아기마다 크게 다르다 (0.77~3.72). S04(IR 25클립)가 가장 어렵고 bias −2.56으로 호흡수를 낮게 잡는다. S05 단독 test(0.77)는 5명 중 가장 좋은 경우라, **일반화 추정치로는 교차검증 평균 2.04 ± 1.06 bpm을 쓴다**
- 주의: S01~S04는 실험 설계(D019 변위 신호, 실험 후보 값)를 정할 때 이미 본 데이터라, 이들을 빼고 평가한 fold도 완전히 처음 보는 데이터는 아니다

## 8. 결과: 긴 숨 간격 경보 (exp006)와 실패 분석
![alarm](../outputs/figures/sig_step5_alarm_timeline_dev.png)

| | GT 사건 (> 4 s) | 감지 | 오경보 | 오경보/시간 |
|---|---|---|---|---|
| dev (80클립, 1.33 h) | 12 | 3 (25%) | 48 | 36.2 |
| test (19클립, 0.32 h) | 0 | – | 4 | 12.6 |
- 경보는 실용 수준이 아니다. 숨 피크가 잡음 피크로 긴 간격을 메우거나(놓침), 작은 숨을 놓쳐 오경보가 난다. 피크 민감도(prominence)를 바꾸면 recall 42% / 오경보 69회/h로 두 오류가 맞바뀐다
- **실패 분석** (`sig_step5_failure.png`, `step5_failure_analysis.json`)
  - 클립 MAE와 2 s 잡음 지표·얼굴 검출률·fallback 비율의 상관은 모두 약하다(|ρ| ≤ 0.21). 단일 원인이 아니다
  - 오차 큰 클립(MAE > 3)은 dev IR 23/64, RGB 3/16. 방향이 + (고조파·잡음 피크)와 − (느린 몸 움직임) 둘 다 있다
  - **숨 위상(부호) 문제**: 숨 F1 < 0.3인 34클립 중 21클립은 신호를 뒤집으면 F1 > 0.7 (GT를 쓴 진단). PCA 부호를 화면 y 방향으로만 맞춰서, 들숨이 화면에서 어느 쪽으로 보이는지(아기 누운 방향)에 따라 피크가 반대 위상에 잡힌다. 호흡수(FFT)는 영향이 없지만 숨 시점과 경보에는 영향이 크다
- 처리 시간 (노트북 CPU, i5-10210U): ROI crop flow 중앙 13.6 ms/frame(최대 29 ms) → 10~15 fps 영상을 실시간으로 처리 가능. 검출은 1 s마다 약 0.9 s


## 9. 한계
1. **평가 대상이 아기 5명뿐**이다. 5명 교차검증(leave-one-subject-out)으로 아기마다 test를 했지만 MAE가 0.77~3.72 bpm으로 편차가 크고, 표준편차(1.06)도 5개 값에서 구한 것이라 불확실하다. AIR-400(10명) 평가는 하지 못했다 (D018)
2. **S05에는 4 s 초과 숨 간격이 없다** → test에서 경보 recall을 측정할 수 없고 오경보율만 본다. dev의 GT 사건도 12개뿐이다
3. GT는 숨 시점뿐이다. 호흡 깊이·진폭 GT가 없어 "신호 약화"를 진폭으로 평가할 수 없다 (D014)
4. ROI 품질은 검출률·jitter 수치로만 평가했다. **육안 검수는 미실시** (샘플 15개는 만들어 둠). 검출기는 영유아 전용으로 학습되지 않은 COCO 모델이다
5. 2 s 주기 압축 잡음의 원인을 확인하지 못했다. 같은 카메라·인코딩이 아닌 영상에서는 bg 보정 효과가 다를 수 있다
6. D019(변위 신호)와 실험 후보 값은 dev(S01~S04)를 보고 정했다. 그래서 교차검증에서 S01~S04를 빼고 평가한 fold도 설계 단계에서 이미 본 데이터다. 처음부터 보지 않은 아기는 S05 한 명뿐이다
7. 처리 해상도 480x270 하나만 썼다. 960x540의 정확도 이득은 확인하지 않았다
8. 노트북 CPU 오프라인 처리다. 검출(1 s마다 약 0.9 s)과 flow를 합치면 실시간에 가깝지만 실제 스트리밍으로 검증하지 않았다
9. 의료기기가 아니며 임상 검증을 하지 않았다

## 10. 재현 방법
```powershell
python -m pytest -q
python experiments/exp001_roi_detection.py --no-grid      # ROI 검출 (노트북 CPU 약 1.5~2 h)
python scripts/extract_motion.py                          # ROI crop flow (약 30 min)
python experiments/exp002_rr_experiments.py               # 실험 4개 (dev)
python experiments/exp002_rr_experiments.py --final       # test S05 1회
python experiments/exp007_loso.py                         # 5명 교차검증 (캐시만 사용, 약 5 s)
python experiments/exp006_alarm.py                        # 경보 사건 평가
python scripts/list_alert_cases.py                        # 경보 사례 목록 (앱 Alert Cases 탭)
python scripts/analyze_failures.py                        # 실패 분석
streamlit run app/streamlit_app.py                        # 데모 (streamlit 설치 필요)
```
환경: Windows, Python 3.11, OpenCV, PyTorch CPU 2.15 + ultralytics 8.4.233 (AGPL-3.0). 기기: laptop-MX250 (i5-10210U)

## 11. 참고문헌
- L. Song, H. Bishnoi, S. K. R. Manne, S. Ostadabbas, B. J. Taylor, M. Wan. "Overcoming Small Data Limitations in Video-Based Infant Respiration Estimation." WACV 2026. arXiv:2512.06888. https://github.com/michaelwwan/air-400
- S. K. R. Manne et al. AIR-125 (Infant Respiration Estimation). https://github.com/ostadabbas/Infant-Respiration-Estimation (원 논문 서지사항은 확인 후 보완)
- G. Farnebäck. "Two-Frame Motion Estimation Based on Polynomial Expansion." SCIA 2003
- Ultralytics YOLOv8 (AGPL-3.0). https://github.com/ultralytics/ultralytics
- J. M. Bland, D. G. Altman. "Statistical methods for assessing agreement between two methods of clinical measurement." Lancet 1986
