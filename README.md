# Infant Safety Monitoring

컴퓨터비전 기반 영유아 수면 안전 모니터링 — 한동대 Computer Vision 기말 프로젝트.
**학술·기술 검증용 프로토타입이며 의료기기가 아님.**

## 파이프라인 (계획)
```
영상(MP4/웹캠) → 전처리 → ROI(가슴·복부) → 움직임(Optical Flow) → 호흡 신호 → 필터 → RR 추정
                                     └→ (확장) 검출 · 추적 · 자세 → 이상 상황 규칙 → 경고
```
각 단계는 `src/ism/` 아래 독립 모듈이고, `experiments/`의 스크립트에서 조합한다. 평가는 `ism.metrics`로 통일한다.

## 설치 (Windows, PowerShell)
`<X>`는 그 기기에서 C:가 아닌 여유 있는 드라이브다 (데스크톱 `E:`, 노트북 `D:`). 실제 경로는 `configs/local.yaml`에 적는다.
```powershell
# 1) 캐시를 <X>: 로 (기기마다 한 번, 사용자 환경변수)
setx PIP_CACHE_DIR <X>:\Cache\pip
setx TORCH_HOME <X>:\Cache\torch
setx HF_HOME <X>:\Cache\huggingface
setx YOLO_CONFIG_DIR <X>:\Cache\ultralytics
setx MPLCONFIGDIR <X>:\Cache\matplotlib
# 2) 새 터미널을 연 뒤, 설치하는 터미널에서만 TEMP/TMP도 <X>: 로 (setx 하지 않음)
#    pip·설치 관리자의 임시 압축 해제가 C:\Users\...\Temp 를 채우는 것을 막는다
New-Item -ItemType Directory -Force <X>:\Cache\tmp | Out-Null
$env:TEMP = "<X>:\Cache\tmp"; $env:TMP = "<X>:\Cache\tmp"
py -3.11 -m venv <X>:\Environments\ism
<X>:\Environments\ism\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy configs\local.example.yaml configs\local.yaml   # 경로를 <X>: 로 수정
python scripts\check_environment.py --save
python -m pytest -q
```
**torch를 설치할 때도(Phase 3~4, D005) 같은 터미널 설정을 먼저 한다.** torch CUDA 휠은 2 GB가 넘고 설치 중 임시 파일이 그만큼 더 생긴다.
```powershell
$env:TEMP = "<X>:\Cache\tmp"; $env:TMP = "<X>:\Cache\tmp"; $env:PIP_CACHE_DIR = "<X>:\Cache\pip"
pip install torch --index-url https://download.pytorch.org/whl/<cuXXX>   # 드라이버가 지원하는 CUDA 버전에 맞춤
```
Step 3 ROI 검출(D015)은 CPU torch로 충분하다 (노트북 기준 검출 1회 약 0.7 s). ultralytics는 **AGPL-3.0**:
```powershell
$env:TEMP = "<X>:\Cache\tmp"; $env:TMP = "<X>:\Cache\tmp"
pip install ultralytics==8.4.233          # CPU torch·torchvision을 함께 설치 (노트북: torch 2.15.0, torchvision 0.29.2)
# 가중치: AIR-400 서버 ROI Detectors/ → <X>:/Models/air400_roi/ (sha256은 docs/DECISIONS.md D015)
```

## 구조
| 경로 | 내용 |
|---|---|
| `src/ism/io` | 영상 입력 (probe, iter_frames) |
| `src/ism/metrics` | 성능 지표 — `docs/METRICS.md` |
| `src/ism/detection` | YOLO 몸·얼굴 검출, torso/official/배경 ROI (D015~D017) |
| `src/ism/motion` | ROI crop Farneback optical flow |
| `src/ism/respiration` | 1D 신호(PCA·변위), 대역통과, 호흡수(FFT·피크), 경보 |
| `src/ism/viz` | 앱 영상 탭용 프레임 합성 (ROI 박스, 얼굴 블러, flow HSV·화살표) |
| `app/streamlit_app.py` | 데모, 사이드바 메뉴 (Demo Reel / How It Works / Live Monitor / Alert Cases / Experiment Cases / Experiments / Analysis / Video) — `streamlit run app/streamlit_app.py` |
| `scripts/` | 환경 점검, 데이터 구조 확인, 다운로드(dry-run 기본) |
| `experiments/` | expNNN 실험 스크립트 |
| `docs/` | 진행, 결정, 실험, 데이터, 참고문헌, 지표 |
| `AGENTS.md` / `CLAUDE.md` / `.claude/skills/` | AI 에이전트 지침 |
