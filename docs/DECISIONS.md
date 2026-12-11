# DECISIONS

형식: 날짜 · 결정 · 이유 · 고려한 대안

### D001 · 2026-12-11 · 문서를 8개에서 6개로 줄임
- ROADMAP은 PROGRESS에 합치고, OVERVIEW와 ARCHITECTURE는 README와 AGENTS로 옮김. METRICS를 추가
- 이유: 문서가 많으면 갱신이 누락돼서 금방 낡음
- 대안: 원안 8개 문서

### D002 · 2026-12-11 · AGENTS.md를 원본으로, CLAUDE.md는 `@AGENTS.md` import
- 이유: 두 지침 파일이 서로 충돌하지 않게 원본을 하나로 둠
- 대안: 두 파일에 같은 내용을 복사해서 동기화 (충돌 위험)

### D003 · 2026-12-11 · conda + pyflow 대신 venv + OpenCV Optical Flow
- 이유: pyflow는 Windows에서 컴파일이 번거롭고, Farneback/LK는 수업에서 다룬 알고리즘이라 원리 이해에도 유리
- 대안: 공식 conda 환경(Python 3.9) 재현 → 공식 모델을 재현해야 할 때만 별도 환경으로 구성

### D004 · 2026-12-11 · 미사용 모듈 폴더를 미리 만들지 않음
- detection/tracking/pose/anomaly 폴더는 실제로 구현할 때 생성
- 이유: 빈 구조가 있으면 불필요한 추상화가 생김

### D005 · 2026-12-11 · PyTorch는 Phase 3~4에서 GPU 확인 후 설치
- 이유: 용량이 2GB 이상이고, CUDA 버전에 맞는 휠을 골라야 함

### D006 · 2026-12-11 · 지표 모듈을 Phase 0에 먼저 구현
- 이유: 실험마다 지표를 따로 구현하면 정의가 달라져서 비교가 불가능해짐. 테스트로 정답을 고정해 둠

### D007 · 2026-12-11 · venv·캐시·데이터·모델 경로를 D: → E: 로 변경
- 변경: venv `E:/Environments/ism`, 캐시 `E:/Cache/{pip,torch,huggingface,ultralytics}`, 데이터 `E:/Datasets`, 가중치 `E:/Models`
- 이유: 환경 점검 결과 C: 여유 9.4 GB, D: 여유 약 100 GB(사용률 80%)인 반면 E: 는 여유 약 464 GB이고 프로젝트도 E: 에 있음. AIR-400 영상과 torch(2GB+) 캐시를 감당하기에 E: 가 안전
- 대안: D: 유지 → 데이터셋 전체를 받으면 여유 공간이 빠듯해짐

### D008 · 2026-12-11 · AIR-125 S06~S08(유튜브 링크 영상)은 dev에서 제외
- 상황: AIR_125.zip에는 S01~S05의 mp4 99개만 있음. S06~S08은 hdf5 26개와 `s06-s07-s08-yt-links.xlsx`(유튜브 링크)만 제공됨
- 결정: dev는 일단 AIR-125 S01~S05 (영상 99개)로 하고, S06~S08은 받지 않음
- 이유
  1. 유튜브 영상을 내려받는 것은 유튜브 이용약관과 원 게시자 권리 문제가 있어서, 데이터셋 이용 조건과 별개로 판단해야 함
  2. 링크 영상은 재인코딩·편집·삭제될 수 있어서 hdf5 GT와 프레임 동기화가 맞는지 따로 검증해야 함
  3. 99개(5명)로도 Phase 2~3의 로더·baseline 개발에는 충분함
- 대안: 필요해지면 별도 이슈로 유튜브 약관과 GT 동기화를 검토한 뒤 추가

### D009 · 2026-12-11 · dev = AIR-125, test = AIR-400 확장분, 피험자 단위 split, test는 최종 1회만 평가
- dev: `air125/S01`~`S05` (영상 99개, IR 74 / RGB 25). test: `air400/S01`~`S10` (라벨 쌍 275개, Step 8에서 다운로드). 목록은 `configs/splits.yaml`
- 피험자 단위로 나누는 이유: 같은 아기의 클립은 체형·침구·카메라·조명이 같아서, 클립 단위로 섞으면 test 성능이 부풀려짐 (정보 누수). AIR-400 논문도 subject-wise CV를 씀
- AIR-125와 AIR-400의 ID는 겹치지만 다른 아기이므로 `air125/`, `air400/` 접두어로 구분
- test는 알고리즘·파라미터·임계값을 dev에서 모두 확정한 뒤 **최종 1회만** 평가하고, test 결과를 보고 다시 튜닝하지 않음
- **결과는 항상 RGB/IR을 분리해서 보고한다** (전체 수치와 함께 IR, RGB 각각). dev는 IR 75%, test는 논문 기준 IR 91.5%라서 합친 수치만으로는 두 세트를 비교할 수 없음
- **B안(AIR-400 피험자 일부를 dev로 옮기는 것)은 test 지표를 보기 전에만 허용한다.** test를 한 번이라도 평가한 뒤에는 split을 바꾸지 않음
- 대안: A안 = 지금 구성 (채택, IR이 dev에 부족하지 않음). B안 = dev와 test의 영상 특성 차이가 드러나면 air400/S01, S03(30개)을 dev로 이동

### D010 · 2026-12-11 · PR 기본 merge 방식은 merge commit
- 결정: `gh pr merge <N> --merge --delete-branch`. squash나 rebase는 사용자가 지시할 때만 쓴다
- 이유: 이슈 번호가 붙은 작은 커밋(`feat: ... (#N)`)을 main 이력에 그대로 남겨서 실험·결정과 커밋을 추적하기 쉽게 하고, PR 경계는 merge 커밋으로 구분한다
- 대안: squash merge → 이력은 깔끔하지만 PR 안의 단계별 커밋(이용 조건 기록, split 결정 등)이 하나로 합쳐짐
- 첫 적용: PR #9 (`2c9f9ca`)

### D011 · 2026-12-11 · AIR 로더: GT 샘플 i = 영상 프레임 i, fps는 영상 기준, IR/RGB는 채도로 판정
- 근거 (dev 99개 전수, 노트북): GT 길이 = 디코딩 프레임 수 = 컨테이너 frame_count 99/99 → 별도 시간 보간 없이 프레임 번호로 맞춘다. 길이가 다르면 `load_clip(strict=True)`가 오류
- IR/RGB: HSV 채도 평균(10프레임 샘플) < 28 → IR. 실측 IR 5.7~22.7, RGB 33.3~53.5
- 대안: fps로 판정(IR 10 / RGB 15) → dev에서는 완벽히 갈리지만 녹화 설정의 우연이라 AIR-400(RGB 15~30 fps)에서 깨질 수 있음. 파일명에는 정보 없음
- 구현: `src/ism/io/air.py` (#7)

### D012 · 2026-12-11 · GT 호흡수 = impulse 간격 기반
- `RR_gt = 60·fps / mean(diff(창 안 impulse 프레임 번호))`, 창 안 impulse 2개 미만이면 NaN. 창 30 s, 1 s 간격 (`windowed_rates_from_events`)
- 이유: impulse가 숨 하나하나의 시점이고(`respiration` 극대와 내부 2375/2375 일치), 간격 평균은 연속값이라 양자화가 없다
- 기각: 창 안 impulse **개수** × 60/창 길이 → 30 s 창에서 숨 1개 = 2 bpm 단위 양자화(±2 bpm). dev에서 두 방식 차이 평균 0.67, 최대 4.82 bpm (`outputs/metrics/step2_gt_stats.json`)
- 기각: `respiration` 파형 FFT → 파형이 impulse에 고정 커널을 씌운 합성 신호라 정보가 더 없고(D014), FFT 주파수 해상도(30 s 창 2 bpm)에 묶임
- GT 정의 비교 (dev 3039창, `rate_errors`, 기준 = D012 간격 방식, 노트북 재계산):

  | 비교 방식 | MAE | Acc@1 | Acc@3 | bias |
  |---|---|---|---|---|
  | `respiration` FFT (`windowed_rates`, 0.25~1.5 Hz) | 0.90 | 77.7% | **95.4%** | +0.26 |
  | 개수 방식 (개수 × 2) | 0.67 | 75.7% | 99.8% | −0.04 |
  - FFT 행은 데스크톱 세션 결과(MAE 0.90, 95.4%)와 소수점까지 같음 → 재구현 검증. GT를 어떻게 정의하느냐에 따라 이미 1 bpm 가까이 달라지므로, 예측 MAE도 이 정도 차이는 정의 차이일 수 있다
- 결정 시점: 데스크톱 Step 2 세션(유실). 식·NaN 규칙·기각 사유는 사용자 확인, 이름은 #13 코멘트. 노트북에서 수치 재확인

### D013 · 2026-12-11 · Optical Flow 처리 해상도 후보 480x270, 960x540 (확정 보류)
- exp000 (laptop-MX250, CPU Farneback, levels 3 / winsize 15): ms/frame 1080p 725 / 575, **960x540 125 / 126, 480x270 33 / 35**, 240x135 10 / 12 (RGB / IR). 실시간 배율(RTF) 960x540 0.54 / 0.80, 480x270 2.0 / 2.9
- 1080p는 RTF 0.1~0.2라 제외. 960x540은 노트북에서 실시간이 안 되지만 오프라인 평가에는 쓸 수 있음 → 정확도 이득이 있을 때만 채택
- 240x135는 #12 빠른 점검용. 정확도: Step 4(#13)에서 같은 후보로 MAE 비교 후 확정. 데스크톱 수치는 기기 컬럼을 달리해 따로 기록

### D014 · 2026-12-11 · `respiration` 파형은 평가 신호로 쓰지 않는다 (impulse만 GT)
- 발견: dev 99개 모두 `respiration = impulse * 고정 커널`(폭 15프레임, 최대 0.1995). 73개는 완전히 일치하고, 26개는 클립 처음·끝 6프레임 안에서만 다르다(클립 밖 숨의 꼬리 → 원본 긴 녹화에서 GT를 만든 뒤 잘랐다고 추정)
- 결과: 진폭·호흡 깊이 정보가 없다. `waveform_correlation`을 이 파형과 계산하면 시점 일치만 보는 셈이므로 "파형 유사도"로 보고하지 않는다. 숨 시점 비교는 `breath_matching`으로
- 대안: 파형 상관을 주 지표로 쓰기 → 의미가 부풀려져 기각

### D015 · 2026-12-11 · ROI 검출기: AIR-400 제공 YOLO 가중치 (body = 공식 COCO yolov8m), 1초에 1번 검출, CPU torch
- 가중치: AIR-400 서버 `ROI Detectors/` → `<models>/air400_roi/`. sha256 `<models>/air400_roi/SHA256SUMS.txt`
  - `yolov8m.pt` 52,136,884 B, sha256 `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`
  - `yolov8n-face.pt` 6,389,512 B, sha256 `d545bf1add5aa736a4febac4f4f9245a6d596cd0fe70d5d57989fe0cb9e626ca`
- **해시 비교: AIR-400의 `yolov8m.pt` = Ultralytics 공식 COCO `yolov8m.pt`(GitHub release v8.4.0)와 sha256·바이트 완전 동일** → 영유아 전용으로 학습한 모델이 아니다. 80클래스 COCO 모델이고 `person`(class 0)으로 아기를 찾는다. 공식 코드도 class 0만 쓴다
- `yolov8n-face.pt`: 1클래스 `face` PoseModel(얼굴 box + 랜드마크), 옛 ultralytics 모듈 경로를 쓰는 제3자 가중치. 로드 전에 pickle이 참조하는 클래스를 실행 없이 확인함(torch·ultralytics 클래스만, 의심 항목 없음). 출처·학습 데이터·라이선스 미표기
- 설정은 AIR-400 공식 코드와 같게: body conf 0.25, face conf 0.5 + 0/90/180/270° 회전 재검출, NMS IoU 0.7, imgsz 640. 얼굴 후보는 중심이 몸 box 안에 있는 것을 우선(다른 사람 얼굴 방지, 우리 추가)
- 검출 주기 1 s(`roi.every_s`), 검출 box 좌표에 시간 median(5회, 가장자리는 끝 값 반복) → 프레임 사이 선형 보간. 공식 코드는 10프레임마다 + 클립 하나의 고정 box
- torch: **CPU 휠** (노트북 MX250 2 GB는 Pascal이라 최신 CUDA 휠 지원이 불확실하고, 휠 2.6 GB vs 0.1 GB). 설치된 버전 torch 2.15.0(PyPI CPU)·torchvision 0.29.2·ultralytics 8.4.233. 검출 1회(body + face×4) 약 0.69 s
- **라이선스: ultralytics와 공식 YOLOv8 가중치는 AGPL-3.0.** 이 프로젝트는 라이브러리로 import만 하고 수정·재배포·네트워크 서비스 제공을 하지 않는다. 저장소가 public이라 소스 공개 조건과도 충돌하지 않음. 상용화·서비스화하면 다시 검토(Enterprise 라이선스 또는 다른 검출기). 가중치 파일은 git에 넣지 않는다
- 대안: (1) 영유아 데이터로 직접 미세조정 → 라벨이 없고 범위 초과 (2) MediaPipe/OpenPose 자세 추정으로 몸통 → Phase 4 후보 (3) 배경 차분·움직임 영역 → 아기가 거의 안 움직여서 불안정

### D016 · 2026-12-11 · AIR-400 공식 ROI 방식은 비교 기준선으로 유지
- `official_roi(body, face)` = 공식 `_derive_chest_box`를 그대로 옮김 (한 변 = 몸 box 짧은 변인 정사각형, 몸 중심에서 얼굴 쪽으로 20% 이동). 참조 구현과 무작위 300건 일치 테스트
- 캐시에 torso와 함께 프레임별로 저장. Step 4·5 실험에서 **공식 방식 vs 우리 torso 규칙 vs 몸 box 전체**를 같은 신호 추출로 비교한다
- 이유: 우리 규칙이 나은지 판단하려면 논문 저자의 방식이 기준이어야 함. 공식 방식은 머리·다리를 일부 포함할 수 있다

### D017 · 2026-12-11 · torso ROI 규칙과 배경 기준 ROI
- torso: (얼굴 중심 − 몸 중심) 큰 축으로 머리 방향 판단 → 몸 box에서 얼굴의 몸 쪽 끝까지(머리) 제거 → 남은 길이의 목 쪽 60% × 폭 가운데 70%. 얼굴이 없거나 남은 길이 < 20%면 몸 box 가운데 50%×50%
  - 클립 안에서 얼굴이 한 번이라도 검출되면 얼굴 box도 몸처럼 median+보간해서 모든 프레임에 쓴다 (아기 자세가 거의 변하지 않음). 얼굴 검출이 드문 클립은 소수 검출에 좌우되므로 육안 검수로 확인
  - 60% / 70%는 초기값. 육안 검수와 Step 4 결과로 조정
- 배경: torso 중앙값 크기, 클립 전체 몸 box 중앙값 기준, 몸 box 밖에서 여유가 가장 큰 쪽 빈 공간의 가운데. 클립 안에서 고정(배경이 움직이면 기준이 안 됨). 들어갈 곳이 없으면 겹침이 가장 적은 모서리 + `bg_ok=false`
