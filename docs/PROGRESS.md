# PROGRESS

## 로드맵
| Phase | 내용 | 완료 기준 | 상태 |
|---|---|---|---|
| 0 기반 | 폴더 구조, venv, 문서, 지침, 지표 모듈 | `check_environment.py` 통과, pytest 통과, 첫 커밋 | ✅ (#1, #2·#3 남음) |
| 1 데이터 확보 | 약관 확인, AIR-125(dev) 다운로드, split | DATASET.md 약관 기록, AIR-125 로컬 확보, splits.yaml | ✅ (#4, #5) |
| 2 데이터 분석 | 구조 확인, 로더, GT 시각화 | 영상 1개 + GT 파형을 같은 시간축에 그린 그림 | ✅ (#6 #7 #8, PR #14) |
| 3 Baseline | ROI → Optical Flow → 필터 → FFT → RR | GT 대비 MAE 계산 (exp001) | ⬜ |
| 4 확장 | 검출/추적/자세/이상 감지 중 선택 | 선택한 기능별 실험 1개 이상 | ⬜ |
| 5 통합·평가 | 데모, 비교표, 보고서 | 데모 영상 + 보고서 | ⬜ |

## 현재 상태
- Phase 0 (2026-12-11, #1 닫힘, 커밋 `ceb1d4f`)
  - 지표 모듈 `src/ism/metrics/`, 영상 입력 `src/ism/io/video.py`, 테스트 21 passed
  - 스크립트: check_environment / inspect_dataset / download_dataset(기본 dry-run)
  - AGENTS.md, CLAUDE.md, `.claude/skills/` 6종 (issue-workflow 포함), `.gitattributes`
  - 경로 E: 전환 (D007), Python 3.11.9 venv `E:/Environments/ism`
  - GitHub: Flowba104/cv_final_InfantSafetyMonitoring, 라벨·milestone, 이슈 #1~#8
- Phase 1 (2026-12-11, 브랜치 `data/5-air125-download`, #4·#5)
  - 이용 조건: 데이터 라이선스가 명시되지 않음 → 비상업·재배포 금지·인용·블러/그래프만 쓰는 조건으로 사용자 승인
  - AIR_125.zip 다운로드 (992,984,589 B, sha256 기록, CRC OK), `E:/Datasets/AIR125/AIR_125`에 압축 해제
  - dev = air125/S01~S05, 영상 99개 (IR 74 @10fps / RGB 25 @15fps). S06~S08은 유튜브 링크라 제외 (D008)
  - test = air400/S01~S10, 라벨 쌍 275개, 미다운로드 (D009, `configs/splits.yaml`)
  - HDF5: `filename`, `impulse`(0/1), `respiration`. 99개 전부 길이 = 영상 프레임 수

- Step 2 재시작 (2026-12-11, 노트북, 브랜치 `feat/7-air-loader-gt`를 main에서 새로 만듦)
  - 데스크톱에서 진행한 Step 2 브랜치는 push되지 않아 유실 → **노트북에서 다시 구현**하기로 결정
  - ⚠️ **데스크톱에 남은 옛 `feat/7-air-loader-gt`는 절대 push하지 않는다. 데스크톱을 켜면 로컬 브랜치를 삭제**(`git branch -D`)하고 origin에서 다시 받는다
  - 복원 근거와 출처 (이슈 코멘트와 대조함)
    - **D012 GT 호흡수 정의 (확정, 출처: 사용자 확인)**: `RR_gt = 60·fps / mean(diff(창 안 impulse 프레임 번호))`, 창 안 impulse가 2개 미만이면 NaN. "창 안 impulse 개수 × 60/창 길이" 방식은 **±2 bpm 양자화 문제로 기각**(30 s 창에서 숨 1개 차이 = 2 bpm). 이슈 #13 코멘트에는 "impulse 간격 기반(D012)"이라는 이름만 있고 식·NaN 규칙·기각 사유는 없음
    - **D013 처리 해상도 후보**: 480x270, 960x540 (#12 코멘트). exp000 속도 + Step 4 정확도로 확정 예정 (#13)
    - **#12 코멘트 수치 (데스크톱, 노트북에서 재확인 대상)**: `check_gt_vs_motion.py`(240x135, 중앙 평균 flow_y)에서 RGB air125/S01/001·S01/007 움직임 FFT 피크 60.0~60.1 bpm (GT 23.8, 19.9 bpm) → GOP 의심. dev GT 호흡수 최대 42.7 bpm
    - **#13 코멘트**: 예측 RR을 FFT 방식 vs 피크 간격 방식으로 비교, `breath_matching` F1, 불규칙·긴 호흡 간격 예: S02/008
  - 노트북 환경 (laptop-MX250): E: 없음, C: 여유 2.7 GB → Python 3.11.9 `D:/Python311`, venv `D:/Environments/ism`, 캐시 `D:/Cache/*` (setx, #2 노트북분), 데이터 `D:/Datasets/AIR125` (sha256 일치, CRC OK, 234개 압축 해제), pytest 21 passed

- Step 2 구현 (2026-12-11, 노트북, PR #14 merge `60f306c`)
  - 로더 `src/ism/io/air.py` (D011): dev 99/99 GT 길이 = 프레임 수, 채도로 IR 74 / RGB 25
  - 지표 `windowed_rates_from_events`(D012 GT RR), `breath_matching` (METRICS.md), stss 키프레임 파서 `keyframe_indices`. pytest 28 passed
  - GT 분석 `scripts/analyze_air125_gt.py`: impulse = 숨 마커(2375/2375), `respiration` = impulse × 고정 커널 (D014). 창 RR 17.5~42.7, <15 bpm 0%, 간격 >3/4/5 s = 217/12/3
  - 동기 시각화 `scripts/plot_sync_step2.py` (#8): **GOP 12(60 bpm 원인 아님), 2 s 주기 전역 스파이크(60/99 클립) → 30/60/90 bpm 빗살** (#12 정정 코멘트)
  - exp000 (laptop-MX250): 480x270 RTF 2.0~2.9, 960x540 RTF 0.54~0.80 (D013 보강)
  - 문서: DATASET 구조 확정·한계 6개, DECISIONS D011~D014, EXPERIMENTS, #12·#13 메모

## ⏯ 재개 방법 (2026-12-11 14:40, 노트북 종료 전, 마감 23:00, D018 축소 범위)
- 브랜치: `feat/12-roi`(PR #15 draft, Step 3) ← `exp/13-rr-estimation`(PR #16 draft, Step 4, 지금 작업 브랜치)
- ROI 검출 68/99 완료, 캐시 `D:/Cache/ism/roi/*.json`. 다시 실행하면 캐시된 클립은 건너뜀 (남은 31개 약 35분):
  `$env:YOLO_CONFIG_DIR='D:\Cache\ultralytics'; python -u experiments/exp001_roi_detection.py > D:/Cache/tmp/exp001.log`
- 그다음: `python scripts/make_roi_review.py` (검수 15개 → 사용자 ok/ng) → `python scripts/extract_motion.py` (30~50분) → `python experiments/exp002_rr_experiments.py` → `--final` (S05 1회) → 문서
- 승인 대기: streamlit 설치(약 60 MB), 피크 prominence를 S01~S04로 정하는 5번째 파라미터 추가 여부

## 다음 작업
1. **Step 3 (#12, 브랜치 `feat/12-roi`)**: YOLO body/face 검출 → torso ROI·배경 ROI (`src/ism/detection/roi.py`), dev 99개 검출률, 육안 검수(overlay는 사용자만 봄), 2 s 잡음이 배경 ROI에도 있는지 (#12 배경 메모)
2. **Step 4 (#13)**: FFT(A) vs 피크 간격(B), `rate_errors` + `breath_matching`, 480x270 vs 960x540 → D013 확정. **flow는 ROI crop에만 계산 → 해상도별 시간 재측정** (#13 ROI crop 메모), 배경 빼기 보정 후보
- 데스크톱: 옛 `feat/7-air-loader-gt` 삭제(원격 브랜치가 지워져서 push하면 거부되지 않고 새로 생김), exp000 desktop-RTX2070 행 추가
- 남은 Phase 0: #3 프로젝트 방향·마감 결정 (#2는 노트북분 완료, 데스크톱 E: 분 남음)

## 사용자 결정 필요
- 프로젝트 방향: (A) AIR-400 호흡 추정을 정량 핵심 실험 + 다인원/자세는 정성 데모, (B) 다인원 낮잠 모니터링 메인 + 평가 데이터 별도 확보
- 기말 마감일 → 단계별 주차 배정

## 환경 점검 결과
2026-12-11, `outputs/logs/environment.md`
- Python 3.11.9 (venv), numpy 2.4.6, scipy 1.17.1, opencv 5.1.0, h5py 3.16.0, pandas 3.1.2
- GPU: RTX 2070 8GB, 드라이버 610.88 → torch는 Phase 3~4에서 CUDA 휠 선택 (D005)
- 디스크: C: 여유 9.8 GB(부족, 캐시 금지), D: 102 GB, E: 497 GB
- ffmpeg 없음 (필요해지면 설치), 캐시 환경변수 미등록
- 참고: opencv가 5.x 메이저 버전으로 설치됨. 현재 테스트는 통과, Optical Flow API 사용 시 확인
