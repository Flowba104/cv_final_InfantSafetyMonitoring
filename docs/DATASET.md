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

### 실제 구조 (AIR-125) — 초안, 2026-12-11 확인
확인 방법: `scripts/inspect_dataset.py E:/Datasets/AIR125 --max-videos 5 --max-h5 5` (→ `outputs/logs/inspect_AIR125.md`)
+ 99개 영상 전체 스캔 (각 영상에서 12프레임 샘플, 채널 간 차이·채도, HDF5 길이 → `outputs/logs/air125_video_scan.csv`, git 제외)
- **폴더 규칙**: `E:/Datasets/AIR125/AIR_125/S0N/NNN.mp4` + 같은 이름의 `NNN.hdf5` (3자리 0 채움)
  - S01 21개, S02 15개, S03 19개, S04 25개, S05 19개 = **mp4 99개, 전부 hdf5와 짝이 맞음**
  - S06(10), S07(11), S08(5)은 hdf5만 있음 (S08은 001이 없고 002부터 시작). 영상 링크는 `AIR_125/s06-s07-s08-yt-links.xlsx`
- **영상**: 전부 1920x1080, fourcc FMP4. 길이 60 s (S03 001~005는 54 s, 540프레임)
- **RGB / IR**: 채널 간 평균 차이가 두 그룹으로 뚜렷하게 나뉨 (IR 4.6~4.9, RGB 14.0~23.4. 채도 중앙값은 IR 5~22, RGB 32~52). 기준값 10으로 판정
  | 피험자 | IR | RGB | 계 |
  |---|---|---|---|
  | S01 | 10 | 11 | 21 |
  | S02 | 10 | 5 | 15 |
  | S03 | 19 | 0 | 19 |
  | S04 | 25 | 0 | 25 |
  | S05 | 10 | 9 | 19 |
  | **계** | **74** | **25** | 99 |
  - **IR = 전부 10 fps, RGB = 전부 15 fps** (예외 없음). 논문의 "IR recordings are constrained to 10 fps"와 일치
  - 논문의 AIR-125 통계(59.2% IR = 74/125, 30 fps 20.8% = 26/125)와 비교하면 IR 74개가 정확히 일치함. 30 fps 26개는 받지 않은 S06~S08(26개)로 추정 (미검증)
  - IR 영상도 채널 차이가 0이 아님 (4.6~4.9). 색 틴트나 압축 때문으로 추정되며, 로더에서는 회색조로 변환해 쓰는 것을 검토
- **HDF5** (S01 001~005 확인): key `filename`(scalar, object), `impulse`(N,) float64 0/1, `respiration`(N,) float64 0~0.1995
  - **99개 전부 `respiration` 길이 = 영상 프레임 수** → GT가 프레임 단위로 샘플링됨 (fs = 영상 fps로 추정, Step 2에서 검증)
  - `impulse`는 호흡 이벤트 위치 표시로 보임. `respiration`은 그것을 평활화한 파형으로 보임 (미검증, Step 2에서 확인)
- **이상한 점 / 누락**: S03의 54 s 영상 5개, S08에 001.hdf5 없음. 그 외 누락은 없음

### AIR-400 확장분 서버 구성 (다운로드 없이 디렉터리 목록만 확인, 2026-12-11)
| 피험자 | mp4 | `out/*.hdf5` | 클립 크기 |
|---|---|---|---|
| S01 | 20 | 20 | 2.3~2.9 MB |
| S02 | 60 | **40** | 2.6~3.6 MB |
| S03 | 10 | 10 | 3.1~4.8 MB |
| S04 | 25 | 25 | 3.2~6.0 MB |
| S05 | 45 | 45 | 6.9~12 MB |
| S06 | 50 | 50 | 7.0~14 MB |
| S07 | 25 | 25 | 6.4~10 MB |
| S08 | 20 | 20 | 9.2~10 MB |
| S09 | 20 | 20 | 6.7~7.0 MB |
| S10 | 20 | 20 | 7.1~7.4 MB |
| 계 | 295 | **275** | 약 1.76 GB (목록에 표시된 반올림 크기를 합산, mp4 295개 기준) |
- 라벨이 있는 쌍은 275개로 논문과 일치. **S02의 41~60번 mp4 20개는 hdf5가 없음** → test에서 제외
- 파일명은 `1.mp4`처럼 0 채움이 없음 (AIR-125는 `001`). 라벨은 `out/N.hdf5`. `out/`에 png 시각화도 있음
- 그 밖의 폴더와 파일: `original_videos/`, `split_videos/`, `vis_output/`, VIA 주석 json, export csv, breathing_analysis png
- **RGB/IR 구성은 파일명과 크기만으로는 알 수 없음.** 논문 기준으로는 확장분 전체가 91.5% IR (약 252개) / 8.5% RGB (약 23개)이고, 피험자별 분포는 논문 Figure 3에서만 볼 수 있음 (미확인)

### 다운로드 기록
| 날짜 | 대상 | 용량 | 방법 | 비고 |
|---|---|---|---|---|
| 2026-12-11 | AIR_125.zip → `E:/Datasets/AIR125/` | 992,984,589 bytes (서버 크기와 일치) | `download_dataset.py configs/urls_air125.txt --execute` | sha256 `c4075061e71fbf3e9dff87759608a9e9f47a60ec4c2170e53642ac62b9cdb116` (`manifest.csv`). zip CRC 검사 OK. `__MACOSX/`·`.DS_Store`를 제외하고 234개 항목을 `AIR_125/`에 압축 해제 (약 1.0 GB). zip 원본은 유지 |

## 보조 / 보류
| 데이터셋 | 상태 | 이유 |
|---|---|---|
| AI Hub 영유아 행동 영상 | 보류 | 안심존 전용, 원본 반출 불가 |
| NNS in-the-wild | 미사용 | 입 주변 움직임 중심 |
| SmallSleeps | 참고 | 원본 영상 공개 여부 미확인 |

## 직접 라벨링 (필요할 때)
이상 경보와 자세 평가용 GT를 직접 만들 경우: 도구, 라벨 정의, 라벨러, 대상 영상 목록을 여기에 기록한다.
