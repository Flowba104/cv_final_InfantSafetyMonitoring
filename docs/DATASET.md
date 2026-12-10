# DATASET

## 저장 위치 (프로젝트 밖)
```
E:/Datasets/AIR400   E:/Datasets/AIR125   E:/Models
```
경로는 `configs/local.yaml`에서 지정한다. 원본은 읽기 전용으로 다루고 git에 넣지 않는다.

## AIR-400 / AIR-125 (주력)
- 코드: https://github.com/michaelwwan/air-400 (MIT — **코드에만 적용**)
- 데이터 서버: https://coe.northeastern.edu/Research/AClab/AIR-400/ (Google Drive 대체 링크도 있음)
- 논문: Song, Bishnoi et al., "Overcoming Small Data Limitations in Video-Based Infant Respiration Estimation", WACV 2026, arXiv:2512.06888
- GitHub README 기준 (2026-12-11 확인):
  - AIR-125: 피험자 8명(S01–S08), 영상 125개. 피험자 폴더 안에 `.mp4`와 `.hdf5`가 짝으로 있음
  - AIR-400 확장분: 피험자 10명(S01–S10), 영상 275개. 영상은 피험자 폴더, 라벨은 `out/` 하위 폴더
  - **두 데이터셋의 피험자 ID는 서로 독립** (AIR-125 S01 ≠ AIR-400 S01)
  - HDF5 = 호흡 신호 라벨. 내부 key와 schema는 README에 없음
  - ROI Detector: YOLOv8 몸 검출 / 얼굴 검출 가중치 제공
  - 공식 환경: Python 3.9 + conda, pyflow 컴파일 필요

### 이용 조건 — ⚠️ 미확인
- [ ] 서버 `readme.txt` 확인 (영상 라이선스, 학술 사용 조건, 인용 요구사항)
- [ ] 확인 내용 여기 기록 → 사용자 승인 → 다운로드

### 실제 구조 — ⏳ Phase 2에서 `scripts/inspect_dataset.py`로 확인 후 작성
- 폴더 규칙:
- 영상 (해상도 / FPS / 길이 / RGB·IR 구분):
- HDF5 key, shape, fs, 단위:
- 영상 ↔ GT 대응 규칙:
- 이상한 점 / 누락:

### 다운로드 기록
| 날짜 | 대상 | 용량 | 방법 | 비고 |
|---|---|---|---|---|

## 보조 / 보류
| 데이터셋 | 상태 | 이유 |
|---|---|---|
| AI Hub 영유아 행동 영상 | 보류 | 안심존 전용, 원본 반출 불가 |
| NNS in-the-wild | 미사용 | 입 주변 움직임 중심 |
| SmallSleeps | 참고 | 원본 영상 공개 여부 미확인 |

## 직접 라벨링 (필요할 때)
이상 경보와 자세 평가용 GT를 직접 만들 경우: 도구, 라벨 정의, 라벨러, 대상 영상 목록을 여기에 기록한다.
