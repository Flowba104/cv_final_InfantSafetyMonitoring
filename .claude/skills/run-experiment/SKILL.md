---
name: run-experiment
description: 알고리즘 실험을 실행하고 기록할 때 사용 (예: ROI 방식 비교, Optical Flow 파라미터 탐색, 필터 대역 비교). 실험 스크립트 작성 → 실행 → 지표 저장 → EXPERIMENTS.md 기록까지 한 번에 진행한다.
---

# 실험 실행과 기록

## 1. 실험 정의 (실행 전에 사용자와 공유)
- **질문**: 무엇을 알고 싶은가 (예: "가슴 ROI가 전신 ROI보다 RR 오차가 작은가?")
- **비교 대상**: baseline과 변경점 하나 (한 번에 변수 하나만 바꾼다)
- **데이터**: 어떤 피험자와 영상인지 (개발용과 평가용 피험자 분리)
- **지표**: `docs/METRICS.md`에서 고른다. 주 지표 1개 + 보조 지표
- **예상 결과**: 실행 전에 적어둔다 (나중에 해석할 때 비교)

## 2. 스크립트
- `experiments/expNNN_<짧은이름>.py`, NNN은 EXPERIMENTS.md의 다음 번호
- 맨 위에 `PARAMS = {...}` dict. 설정은 `load_config()`로 읽는다
- 결과 저장:
  ```python
  from ism.metrics import save_metrics
  save_metrics("exp003_chest_roi", metrics, PARAMS)   # outputs/metrics/<id>.json + summary.csv
  ```
- 그림 이름 (AGENTS.md §6): 신호·통계 그래프는 `outputs/figures/sig_expNNN_*.png` (커밋 가능, **프레임 금지**), 프레임·오버레이가 들어간 그림은 `frame_expNNN_*.png` (git 제외). 그래프 축에 단위를 표시한다
- 기기 이름은 `load_config()["device"]` (`configs/local.yaml`의 `device`, 예: `laptop-MX250`)를 PARAMS에 넣어 json에 남긴다
- 시드 고정 (`seed` in config)

## 3. 실행
- 먼저 영상 1개로 짧게 실행해서 오류를 확인한 다음 전체를 실행
- 실행 시간이 길면 예상 시간을 먼저 알린다
- **콘솔 출력과 저장된 수치를 그대로 보여준다.** 실행하지 않은 결과를 만들어내지 않는다

## 4. 기록 (`docs/EXPERIMENTS.md`에 추가)
```
### expNNN — <제목> (YYYY-MM-DD)
- 질문 / 가설:
- 데이터: (피험자, 영상 수)
- 기기: (`laptop-MX250` 등. 속도 수치는 같은 기기끼리만 비교)
- 조건: (PARAMS 핵심만)
- 결과: | 지표 | baseline | 변경 | 표
- 해석: 왜 이런 결과가 나왔는지 (가설과 비교)
- 실패/이상 사례: 어떤 영상에서 왜 틀렸는지 (그림 경로)
- 다음 단계:
```
실패한 실험도 똑같이 기록한다. 실패 원인 분석은 보고서의 중요한 재료다.
