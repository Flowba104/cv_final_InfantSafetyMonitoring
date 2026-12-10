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

### 이용 조건 — ✅ 확인 및 사용자 승인 (2026-12-11)
**확인한 근거** (확인일 2026-12-11)
| 출처 | 내용 |
|---|---|
| 서버 `readme.txt` (https://coe.northeastern.edu/Research/AClab/AIR-400/readme.txt, 533 bytes, 2025-12-18 수정) | 데이터 구성 설명만 있음. **라이선스·이용 조건·인용 요구 문구가 없음** |
| GitHub `michaelwwan/air-400` LICENSE | MIT (`Copyright (c) 2025 snowclipsed`). **코드 저장소에 대한 것**이며 영상 데이터에 적용된다는 문구는 없음 |
| GitHub README | 데이터 라이선스 언급 없음. Citation 섹션에 BibTeX 제공 (명시적 인용 의무 문구는 없음) |
| arXiv:2512.06888 페이지 | 논문 자체의 라이선스는 CC BY-NC-ND 4.0. 이는 **논문 문서**에 대한 것이고 데이터 라이선스가 아님 |
| 접근 방식 | 로그인·동의 절차 없는 공개 디렉터리 (Google Drive 대체 링크 동일) |

**논문 본문 인용** (arXiv:2512.06888v1, 2026-12-11 확인)
- 공개 범위: *"We make our dataset, code repository, and trained models available for public use."*
- 윤리 승인 (AIR-400 확장분): *"We collected hours of overnight baby monitor footage from 10 more infant subjects from the same study as in [23], under Northeastern Institutional Review Board approval (IRB #22-11-32)."*
- 수집 방식: *"We provided baby monitor cameras to caregivers, with instructions to mount them overhead for a whole-body view of the infant."*
- 촬영 모드: *"Footage was captured in both RGB and infrared (IR) modes, automatically determined by the camera based on the availability of ambient lighting."*
- 보호자 **동의(consent) 절차나 재배포·2차 이용 범위를 명시한 문장은 본문에서 찾지 못함** (키워드 consent / ethic / privacy / license / release 검색)
- [23] = AIR-125 원 논문 (Manne et al.). AIR-125의 동의·윤리 문구는 원 논문에서 확인해야 함 (미확인)

**이 프로젝트의 사용 조건** (데이터 라이선스가 명시되지 않아 보수적으로 정하고 사용자 승인을 받음, 2026-12-11)
1. **비상업적 사용**: 한동대 Computer Vision 기말 프로젝트 목적에 한정
2. **재배포 금지**: 영상·HDF5·프레임·crop을 git 저장소(public)를 포함한 어디에도 올리지 않음. 외부 API·웹 서비스에 업로드하지 않음
3. **인용**: 보고서와 발표에 Song et al., WACV 2026 (arXiv:2512.06888)을 인용. AIR-125 원 논문(Manne et al.)도 함께 인용
4. **시각 자료**: 보고서와 발표에는 블러 처리한 이미지와 신호 그래프만 사용. 원본 프레임이나 얼굴은 쓰지 않음
5. 저자에게 데이터 이용 조건을 문의 중 (초안: 아래 "저자 문의"). 답장을 받으면 이 절을 갱신

**저자 문의**: 2026-12-11에 초안을 작성했고, 사용자가 직접 발송함. 발송일과 답변은 여기 기록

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
