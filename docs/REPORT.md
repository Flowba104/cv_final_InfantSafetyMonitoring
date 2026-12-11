# 영상 기반 영유아 호흡 움직임 모니터링 — 기말 프로젝트 보고서 (초안)

한동대학교 Computer Vision 기말 프로젝트 · 2026-12-11
> **학술·기술 검증용 프로토타입이며 의료기기가 아니다.** 질식·무호흡을 진단하지 않는다. 이 보고서의 "경보"는 "호흡 움직임 신호 약화 의심" 표시다.
> 그림은 모두 신호·통계 그래프(`outputs/figures/sig_*`)이며 영상 프레임은 넣지 않았다 (데이터 이용 조건, `docs/DATASET.md`).

<!-- RESULTS_SUMMARY -->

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
- 데모: `streamlit run app/streamlit_app.py` (모니터 / 분석 / 실험 결과 탭)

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

<!-- RESULTS_SECTIONS -->

## 9. 한계
1. **test가 아기 1명(S05)**이고 dev도 4명이다. 피험자 간 편차가 커서 일반화 근거가 약하다. AIR-400(10명) 평가를 하지 못했다 (D018)
2. **S05에는 4 s 초과 숨 간격이 없다** → test에서 경보 recall을 측정할 수 없고 오경보율만 본다. dev의 GT 사건도 12개뿐이다
3. GT는 숨 시점뿐이다. 호흡 깊이·진폭 GT가 없어 "신호 약화"를 진폭으로 평가할 수 없다 (D014)
4. ROI 품질은 검출률·jitter 수치로만 평가했다. **육안 검수는 미실시** (샘플 15개는 만들어 둠). 검출기는 영유아 전용으로 학습되지 않은 COCO 모델이다
5. 2 s 주기 압축 잡음의 원인을 확인하지 못했다. 같은 카메라·인코딩이 아닌 영상에서는 bg 보정 효과가 다를 수 있다
6. D019(변위 신호)는 실험 전에 dev를 보고 고친 것이다. test는 보지 않았지만, 설계를 dev에 맞춘 효과가 일부 있을 수 있다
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
python experiments/exp006_alarm.py                        # 경보 사건 평가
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
