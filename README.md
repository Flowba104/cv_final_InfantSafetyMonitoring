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
```powershell
# 캐시를 E드라이브로 (한 번만, 사용자 환경변수)
setx PIP_CACHE_DIR E:\Cache\pip
setx TORCH_HOME E:\Cache\torch
setx HF_HOME E:\Cache\huggingface
setx YOLO_CONFIG_DIR E:\Cache\ultralytics
# 새 터미널을 연 뒤
py -3.11 -m venv E:\Environments\ism
E:\Environments\ism\Scripts\activate
cd E:\oss_final\InfantSafetyMonitoring
pip install -r requirements.txt
pip install -e .
copy configs\local.example.yaml configs\local.yaml
python scripts\check_environment.py --save
python -m pytest -q
```

## 구조
| 경로 | 내용 |
|---|---|
| `src/ism/io` | 영상 입력 (probe, iter_frames) |
| `src/ism/metrics` | 성능 지표 — `docs/METRICS.md` |
| `scripts/` | 환경 점검, 데이터 구조 확인, 다운로드(dry-run 기본) |
| `experiments/` | expNNN 실험 스크립트 |
| `docs/` | 진행, 결정, 실험, 데이터, 참고문헌, 지표 |
| `AGENTS.md` / `CLAUDE.md` / `.claude/skills/` | AI 에이전트 지침 |
