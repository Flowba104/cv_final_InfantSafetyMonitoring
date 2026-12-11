# PROGRESS

## 로드맵
| Phase | 내용 | 완료 기준 | 상태 |
|---|---|---|---|
| 0 기반 | 폴더 구조, venv, 문서, 지침, 지표 모듈 | `check_environment.py` 통과, pytest 통과, 첫 커밋 | ✅ (#1, #2·#3 남음) |
| 1 데이터 확보 | 약관 확인, AIR-125(dev) 다운로드, split | DATASET.md 약관 기록, AIR-125 로컬 확보, splits.yaml | ✅ (#4, #5) |
| 2 데이터 분석 | 구조 확인, 로더, GT 시각화 | 영상 1개 + GT 파형을 같은 시간축에 그린 그림 | ⬜ |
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
  - 복원 근거: D012(GT = impulse 간격 기반)·D013(해상도 후보)·수치는 이슈 #12, #13 코멘트
  - 노트북 환경: E: 없음, C: 여유 2.7 GB → 데이터·venv·캐시는 D: (`configs/local.yaml`)

## 다음 작업 (Step 2: 로더 + GT 동기화 검증, #6 → #7 → #8)
1. **#6 구조 확정**: 피험자별 영상과 HDF5를 더 확인하고, DATASET.md "실제 구조" 초안을 확정
   - ① **`impulse`가 숨 한 번마다 찍히는 마커인지 확인**: 영상 1~2개에서 `respiration` 파형과 그 피크, `impulse=1` 위치를 겹쳐 그림 (`outputs/figures/`). 맞으면 **GT 호흡수 = 창(window) 안의 impulse 개수 → BPM**으로 정의하고 `docs/METRICS.md`, DECISIONS에 기록
   - `filename` key 값이 영상 파일명과 맞는지 확인
2. **#7 로더**: `src/ism/io/`에 AIR-125 로더 (영상 + HDF5, fps는 영상 기준, RGB/IR 판정 포함) + 합성 데이터 테스트. OpenCV 5.x VideoCapture 동작 확인
3. **#8 시각화**: 영상 1개의 프레임 차분 신호와 GT 파형을 같은 시간축에 그림 (IR 1개, RGB 1개)
4. **Flow 처리 해상도 결정 (Step 4 전에)**: 1080p 원본과 축소본(예: 960x540, 480x270)에서 Farneback 처리 시간(ms/frame)을 `ism.metrics` runtime으로 측정 → 정확도·속도를 고려해 해상도를 정하고 DECISIONS에 기록
- 남은 Phase 0: #2 캐시 환경변수 setx (사용자 확인 필요), #3 프로젝트 방향·마감 결정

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
