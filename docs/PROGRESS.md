# PROGRESS

## 로드맵
| Phase | 내용 | 완료 기준 | 상태 |
|---|---|---|---|
| 0 기반 | 폴더 구조, venv, 문서, 지침, 지표 모듈 | `check_environment.py` 통과, pytest 통과, 첫 커밋 | 🟡 진행 중 |
| 1 데이터 확보 | 약관 확인, 샘플 다운로드 | DATASET.md 약관 기록, 샘플 1명분 로컬 확보 | ⬜ |
| 2 데이터 분석 | 구조 확인, 로더, GT 시각화 | 영상 1개 + GT 파형을 같은 시간축에 그린 그림 | ⬜ |
| 3 Baseline | ROI → Optical Flow → 필터 → FFT → RR | GT 대비 MAE 계산 (exp001) | ⬜ |
| 4 확장 | 검출/추적/자세/이상 감지 중 선택 | 선택한 기능별 실험 1개 이상 | ⬜ |
| 5 통합·평가 | 데모, 비교표, 보고서 | 데모 영상 + 보고서 | ⬜ |

## 현재 상태
- Phase 0 스캐폴드 생성 (2026-12-11)
  - 지표 모듈 `src/ism/metrics/` (호흡, 검출, 추적, 자세, 경보, 속도) + 테스트
  - 영상 입력 `src/ism/io/video.py` + 테스트
  - 스크립트: check_environment / inspect_dataset / download_dataset(기본 dry-run)
  - AGENTS.md, CLAUDE.md, `.claude/skills/` 5종
- 경로를 D: → E: 로 변경 (D007): venv `E:/Environments/ism`, 캐시 `E:/Cache`, 데이터 `E:/Datasets`
- Python 3.11.9 설치(py install manager) → venv 생성 → requirements + `pip install -e .` 완료
- `pytest -q`: **21 passed** (2026-12-11), `configs/local.yaml` 생성

## 다음 작업
1. 캐시 환경변수 4개 영구 등록 여부 결정 (`setx ... E:\Cache\...`, 사용자 확인 필요)
2. `git init` + 첫 커밋 (push는 아직 안 함)
3. Phase 1: AIR-400 서버 readme.txt에서 이용약관 확인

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
