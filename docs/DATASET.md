# DATASET

## 저장 위치 (프로젝트 밖)
```
<X>:/Datasets/AIR400   <X>:/Datasets/AIR125   <X>:/Models      (데스크톱 X=E, 노트북 X=D)
```
경로는 기기별 `configs/local.yaml`에서 지정한다. 원본은 읽기 전용으로 다루고 git에 넣지 않는다.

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

### 실제 구조 (AIR-125) — 확정, 2026-12-11 (Step 2에서 노트북으로 전수 재확인, #6)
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
  - **IR = 전부 10 fps(S03 001~005는 컨테이너 fps 9.997), RGB = 전부 15 fps**. 논문의 "IR recordings are constrained to 10 fps"와 일치
  - 논문의 AIR-125 통계(59.2% IR = 74/125, 30 fps 20.8% = 26/125)와 비교하면 IR 74개가 정확히 일치함. 30 fps 26개는 받지 않은 S06~S08(26개)로 추정 (미검증)
  - IR 영상도 채널 차이가 0이 아님 (4.6~4.9). 색 틴트나 압축 때문으로 추정되며, 로더에서는 회색조로 변환해 쓰는 것을 검토
  - 로더 판정은 HSV 채도 평균(영상 전체 10프레임) < 28 → IR (D011). 노트북 재측정: IR 5.7~22.7, RGB 33.3~53.5 → 74 / 25로 위 표와 일치
- **HDF5** (99개 전수): key `filename`(scalar, bytes), `impulse`(N,) float64 0/1, `respiration`(N,) float64 0~0.1995
  - **GT 길이 N = 디코딩 프레임 수 = 컨테이너 frame_count (99/99)** → GT 샘플 i = 영상 프레임 i, fs = 영상 fps (D011)
  - **`filename`은 클립 파일명이 아니라 원본 녹화 파일명** (예: `S01/001` → `nooie_20230116-095602@300000-3.mp4`). 99개 모두 서로 다름. `@300000-3`은 원본 5분 녹화의 몇 번째 조각인지로 보임(미검증)
  - **`impulse` = 숨 한 번마다 1인 마커**: 내부 impulse 2375/2375개가 `respiration` 극대와 같은 프레임. 경계 프레임(0 또는 N−1)의 impulse 6개도 값이 최대 0.1995. impulse가 없는 극대 0개
  - **`respiration` = impulse에 고정 커널(폭 15프레임, 최대 0.1995, 가우시안 모양)을 씌운 합성 파형** (73/99 완전 일치, 26개는 클립 처음·끝 6프레임 안에서만 차이 = 클립 밖 숨의 꼬리). 진폭·깊이 정보 없음 (D014)
  - GT 호흡수 정의: impulse 간격 기반 (D012, `windowed_rates_from_events`)
  - 확인 스크립트: `scripts/analyze_air125_gt.py` → `outputs/metrics/step2_gt_stats.json`, `outputs/figures/sig_step2_gt_*.png`
- **이상한 점 / 누락**: S03의 54 s 영상 5개, S08에 001.hdf5 없음. 그 외 누락은 없음
- **영상 인코딩 특성** (Step 2, `scripts/plot_sync_step2.py`, `outputs/figures/sig_step2_sync_*.png`)
  - **GOP = 12프레임 (99/99, RGB·IR 모두)**. MP4 `stss` 직접 파싱 (`ism.io.video.keyframe_indices`). RGB 15 fps → 0.8 s(75 bpm), IR 10 fps → 1.2 s(50 bpm)
  - **프레임 대부분이 직전 프레임과 거의 같다**: S01/001 899개 중 679개가 평균 차이 < 0.2 (gray). 저비트레이트 인코딩이 작은 움직임을 버리고, 변화가 키프레임에 몰림 (키프레임 차분 평균이 나머지의 4~8배)
  - **2 s 주기 전역 스파이크**: 프레임 차분이 정확히 2 s마다(프레임 번호 ≡ 위상 mod 2·fps) 크게 튄다. 키프레임과 무관. 강한 클립 **60/99** (스파이크 ≥ 20개, 그중 80% 이상이 한 위상): S02 15/15, S04 23/25, S03 14/19, S01-RGB 4/11, S05-RGB 4/9, **S01-IR 0/10, S05-IR 0/10**. 원인 미확인 (카메라 원본 스트림의 2 s 키프레임이 재인코딩 뒤에도 남았다는 가설, 미검증)
  - 이 스파이크가 스펙트럼에서 30/60/90/120/150 bpm 빗살을 만든다 → #12의 "60 bpm 피크"는 GOP가 아니라 이 0.5 Hz 아티팩트의 2차 고조파. **기본파 30 bpm은 영유아 RR 대역 안**

### 한계 (Step 2 정리, 보고서에 명시)
1. **GT는 숨 시점(impulse)뿐이다.** `respiration`은 impulse × 고정 커널인 합성 파형이라 호흡 깊이·진폭이 없다 (D014). "호흡 움직임 신호 약화"를 진폭으로 평가할 GT가 없음
2. **dev에 느린 호흡이 거의 없다**: 30 s 창 RR 17.5~42.7 bpm, 15 bpm 미만 창 0%. 간격 > 4 s는 12번(0.53%), > 5 s는 3번(전부 IR). 이상 감지(긴 간격) 평가에는 표본이 매우 적다
3. **영상 압축 아티팩트**: GOP 12와 2 s 주기 전역 스파이크(60/99)가 RR 대역 안에 성분을 만든다. 움직임 신호 기반 방법은 이를 처리해야 하며, 결과를 피험자별로 보면 아티팩트 유무가 섞여 있다
4. **클립 경계**: GT가 긴 원본 녹화에서 만들어진 뒤 잘려서, 클립 처음·끝의 숨은 impulse 없이 파형 꼬리만 있을 수 있다(26/99). D012 창 RR에는 영향 작음(창 안 impulse만 사용)
5. **dev 규모**: 5명, 99개(IR 74 / RGB 25), RGB는 3명(S01·S02·S05)뿐. RGB 수치는 피험자 3명 기준이라 일반화가 약함
6. `filename` 키는 원본 녹화 이름이라 클립 식별에 쓰지 않는다 (클립 ID = 폴더/파일명)
7. **AIR-400이 제공하는 ROI 검출기는 영유아 전용이 아니다**: body 검출기 `yolov8m.pt`가 Ultralytics 공식 COCO 가중치와 sha256까지 같다 (D015). 성인 위주로 학습된 `person` 클래스라, 이불을 덮었거나 IR 흑백이거나 작게 찍힌 아기에서 검출률이 떨어질 수 있다. 얼굴 검출기도 출처·학습 데이터 미표기. 검출 실패는 ROI 성공률(METRICS §8)로 따로 보고한다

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
