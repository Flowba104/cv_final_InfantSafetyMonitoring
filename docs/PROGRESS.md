# PROGRESS

## ☀ 일어나서 볼 것 (2026-12-11 16시대 작성, 마감 23:00)
**완료한 것** (모두 테스트 57 passed, 데이터 파일 검사 0건 확인 후 커밋·push)
- ROI 검출 99클립 (exp001) → 움직임 캐시 99클립 → dev 실험 4개 (exp002~005) → **S05 test 1회** → 경보 사건 평가 (exp006) → 실패 분석 → Streamlit 앱 3탭 → `docs/REPORT.md` 초안 → `docs/SLIDES_OUTLINE.md`
- PR #15 (Step 3) · PR #16 (Step 4~5) merge commit 방식 merge (아래 "merge 기록")
- **merge 기록**: PR #15 → main `80ed659` (head `cbc7fe5`, worktree에서 46 passed 확인), PR #16 → main `b1bf396` (base를 main으로 바꾼 뒤 merge, 57 passed). 이슈 #12·#13 자동 닫힘, 결과 코멘트 남김. 브랜치 `feat/12-roi`·`exp/13-rr-estimation` 원격·로컬 삭제
- 이 기록 자체는 PR `docs/13-progress-merge`로 merge

**핵심 수치**
| | 값 |
|---|---|
| ROI 검출 (99클립) | 몸 98.5%, 얼굴 64.4% (IR 56% / RGB 89%), jitter 10.7 → 5.2 px |
| 선택된 설정 (dev로 고름) | torso ROI, 배경 보정 off, FFT, 30 s 창, 변위 신호 |
| dev 피험자 평균 MAE | **2.35 ± 0.92 bpm** (torso 2.35 / official 2.97 / body 3.33) |
| **test S05 (1회)** | **MAE 0.77 bpm, Acc@3 94.9%** (IR 0.44 / RGB 1.15), Bland–Altman bias −0.12 [−2.67, 2.44] |
| 경보 > 4 s | dev 사건 recall 3/12 (25%), 오경보 36.2/h · test 오경보 12.6/h → **실용 수준 아님** |
| 처리 시간 | ROI crop flow 13.6 ms/frame (중앙), 검출 0.91 s/회 (1 s마다) |

**실패하거나 건너뛴 것 / 계획과 달라진 것**
- **D019 (계획 밖 수정)**: flow를 속도 그대로 쓰면 FFT가 호흡수 2배(고조파)를 골라 dev MAE 7.5. 누적합(변위)으로 고쳐 2.05. 실험 4개 전에 dev만 보고 고친 설계 수정 → 보고서에 밝혀 둠
- **경보 성능 낮음**: 숨 피크 F1 0.5. 숨 F1 낮은 34클립 중 21개는 PCA 부호 때문에 위상이 반대 (실패 분석)
- 배경 보정은 효과 없음 (변위 신호에서 α ≈ 0.01)
- ROI 육안 검수: 지시대로 건너뜀 ("검출률 기반 평가, 육안 검수는 미실시"로 보고서·EXPERIMENTS에 기록). 15개 샘플은 `outputs/figures/overlay_step3_grid_sample15.png`에 있음 (Claude는 열지 않음)
- 960x540 해상도 비교 생략 (D020), AIR-400 평가 안 함 (D018), 5번째 파라미터(피크 prominence) 튜닝 안 함
- test 평가 1회 재실행: 첫 실행 때 요약 저장이 상세 결과 파일을 덮어써서 이름만 고치고 같은 설정으로 다시 실행 (수치 동일, EXPERIMENTS에 기록)
- **streamlit 미설치** (패키지 설치는 사용자 승인 필요) → 앱은 가짜 streamlit 모듈로 세 탭 코드가 끝까지 도는지만 테스트함 (`tests/test_app_smoke.py`). 실제 화면은 아직 확인 안 됨

**추가 (22:25, #26)**: 탭 → 사이드바 메뉴(선택 화면만 실행). 시연 화면 3개: **Demo Reel** 6장면(낮 S05/001 RGB MAE 0.48 F1 1.00 · 밤 S03/017 IR MAE 0.23 F1 1.00 · 잡음 S03/011 적분 전→후 MAE 26.9→2.8 · 알림 S04/015 · 놓침 S04/010 · 헛경보 S02/014, 선택 기준 `scripts/select_demo_clips.py` → `step6_demo_clips.json`), **How It Works** 4단계(아기 찾기 / flow 화살표 / 신호 3단 / FFT 호흡수), **Experiment Cases**(적분 전후, ROI 3종, 2초 잡음 가슴·배 vs 배경 — 기본 클립 S05/012: 두 영역 모두 2초 잡음 ≥ 0.1 중 0.4–0.6 Hz 상관 최대 0.72). AppTest 무예외

**추가 (22:10, #24)**: Alert Cases 탭 시연용 정리. 사례 구간(숨 멈춤 2 s 전 ~ 끝 2 s 후, 헛경보 최대 10 s) 자동·반복(최대 10회)·0.5배속 재생, 영상(왼쪽, 크게 + 상태 배너 Breathing Normal / ALERT: No breath for 4s+)·그래프(오른쪽, 물결·실제 숨·알림 띠·현재 위치, 한국어 범례) 좌우 배치, 사례 한 줄 설명 자동 생성(원인: 부호 뒤집힘 F1 진단 / 구간 신호 크기). 다른 탭 그래프마다 "이 그래프는 ~" 설명. AppTest 무예외

**추가 (21:50, #20)**: **5명 교차검증 (exp007, leave-one-subject-out)** — 빠진 아기 MAE **2.04 ± 1.06 bpm**, Acc@3 78.5 ± 14.7% (S01 2.00 / S02 1.82 / S03 1.85 / S04 3.72 / S05 0.77), IR 2.35 / RGB 1.57. 5 fold 모두 같은 설정. REPORT 요약·결과(7.1)·한계를 "test 1명" → "5명 교차검증"으로 수정

**추가 (21:40, #21)**: PR #19(영상 탭) merge. 앱 UI 영어 정리(제목 Infant Safety Monitoring, 탭 Live Monitor / Video / Analysis / Experiments / Alert Cases, 상태 Long Breath Interval Alert · Breathing Normal · Signal Unreliable, RR 표시 `RR 24.1 bpm (GT 23.8)`, 앱 면책 문구 삭제 — REPORT에는 유지). **Alert Cases 탭**: 사례 표 → 행 선택/대표 사례 버튼 → 앞뒤 5 s 구간 재생(영상 탭 재생기 공용) + 경보 띠 그래프. 사례 목록 `step5_alert_cases.json`. AppTest 무예외

**추가 (16:20, #18)**: streamlit 1.68.0 설치(사용자 승인), 앱에 **영상 탭** 추가 — 클립 재생/프레임 이동, 박스(몸 파랑·얼굴 노랑·torso 초록·배경 회색), torso flow HSV/화살표, 얼굴 블러, 신호 그래프 + 현재 위치 + GT impulse + 예측/GT 호흡수. AppTest 무예외, 재생 약 실시간. 화면은 사용자가 확인 (Claude는 프레임을 열지 않음)

**직접 해야 하는 것**
1. (설치 완료, 앱 실행 중 http://localhost:8501) 앱 확인. 다시 켤 때: `$env:TEMP='D:\Cache\tmp'; $env:TMP='D:\Cache\tmp'; pip install streamlit` → `streamlit run app/streamlit_app.py` (약 60 MB). 발표 시연은 "프레임 표시" 체크박스를 끈 상태로
2. `docs/REPORT.md` 3.2절 **강의 토픽 이름을 실제 강의 주차·토픽에 맞게 수정** (일반적인 CV 강의 기준으로 적어 둠)
3. 보고서 저자·학번, AIR-125 원 논문(Manne et al.) 서지사항 보완
4. 슬라이드 제작 (`docs/SLIDES_OUTLINE.md` 14장 목차, 그림은 `outputs/figures/sig_*`만). 파이프라인 도식은 새로 그려야 함
5. (선택) ROI 15개 샘플 육안 확인 — 이상하면 보고서 한계에 추가
6. 데스크톱: 옛 `feat/7-air-loader-gt` 로컬 브랜치 삭제 (push 금지)


## 로드맵
| Phase | 내용 | 완료 기준 | 상태 |
|---|---|---|---|
| 0 기반 | 폴더 구조, venv, 문서, 지침, 지표 모듈 | `check_environment.py` 통과, pytest 통과, 첫 커밋 | ✅ (#1, #2·#3 남음) |
| 1 데이터 확보 | 약관 확인, AIR-125(dev) 다운로드, split | DATASET.md 약관 기록, AIR-125 로컬 확보, splits.yaml | ✅ (#4, #5) |
| 2 데이터 분석 | 구조 확인, 로더, GT 시각화 | 영상 1개 + GT 파형을 같은 시간축에 그린 그림 | ✅ (#6 #7 #8, PR #14) |
| 3 Baseline | ROI → Optical Flow → 필터 → FFT → RR | GT 대비 MAE 계산 | ✅ (#12 exp001, #13 exp002~005, PR #15 #16) |
| 4 확장 | 검출/추적/자세/이상 감지 중 선택 | 선택한 기능별 실험 1개 이상 | ✅ 검출(YOLO ROI) + 긴 숨 간격 경보 (exp006) |
| 5 통합·평가 | 데모, 비교표, 보고서 | 데모 영상 + 보고서 | 🟡 앱·보고서 초안·슬라이드 목차 완료, 앱 실제 화면·슬라이드 제작 남음 |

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

- Step 3~5 (2026-12-11 오후, 노트북, D018 축소 범위, 사용자 취침 중 자동 진행)
  - Step 3 (#12, PR #15): `ism.detection.roi` (D015~D017), exp001 99클립. 육안 검수 미실시
  - Step 4 (#13, PR #16): ROI crop flow `ism.motion.flow` (480x270 기준, D020), `ism.respiration.rr` (PCA, 변위 D019, 대역통과, FFT/피크, bg 보정, 경보), `scripts/extract_motion.py`, exp002~005, test S05
  - Step 5: exp006 경보, `scripts/analyze_failures.py`, Streamlit 3탭 `app/streamlit_app.py`, `docs/REPORT.md`, `docs/SLIDES_OUTLINE.md`

## 다음 작업 (마감 후 또는 시간이 남으면)
1. 앱 실제 화면 확인 (streamlit 설치 승인 필요)
2. 숨 위상 부호 결정 규칙 (들숨 방향을 몸 box·머리 방향 기하로 정하기) → 숨 F1·경보 개선 후보
3. AIR-400 test 평가 (D009 원안), 960x540 비교 (D013)
- 데스크톱: 옛 `feat/7-air-loader-gt` 삭제, exp000 desktop-RTX2070 행 추가
- 남은 Phase 0: #3 프로젝트 방향 결정 (사실상 (A) 호흡 추정 중심으로 진행됨)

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
