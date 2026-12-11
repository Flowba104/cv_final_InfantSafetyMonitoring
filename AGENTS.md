# AGENTS.md — 공통 개발 지침 (Claude Code · Codex 공용)

> 이 파일이 에이전트 지침의 **유일한 원본**이다. CLAUDE.md는 이 파일을 import만 한다.
> 지침을 바꿀 땐 이 파일만 수정한다.

## 1. 프로젝트
- 주제: 컴퓨터비전 기반 영유아 수면 안전 모니터링 (한동대 Computer Vision 기말 프로젝트)
- 성격: **학술·기술 검증용 프로토타입. 의료기기 아님.** 질식·무호흡·경련을 "진단"한다고 쓰지 않는다. "움직임 이상 의심", "호흡 움직임 신호 약화" 같은 표현을 쓴다.
- 주력 데이터: AIR-400 / AIR-125 (영유아 호흡 추정, MP4 + HDF5 호흡 GT)
- 현재 단계와 다음 작업: `docs/PROGRESS.md`를 먼저 읽는다.

## 2. 환경
- Windows, Python 3.11 venv. **기기마다 드라이브가 다르다** (데스크톱 E:, 노트북 D: 등). 실제 경로는 각 기기의 `configs/local.yaml`을 참고한다 (예시: `configs/local.example.yaml`)
- 데이터·가중치·venv는 **프로젝트 밖**, C:가 아닌 여유 있는 드라이브에 `<드라이브>/Datasets`, `<드라이브>/Models`, `<드라이브>/Environments/ism`으로 둔다
- 캐시도 같은 드라이브: `PIP_CACHE_DIR, TORCH_HOME, HF_HOME, YOLO_CONFIG_DIR = <드라이브>/Cache/...` (C: 기본 캐시 금지)
- 코드·스크립트에 드라이브 경로를 쓰지 않는다 → `ism.config.load_config()`
- 설치는 `pip install -r requirements.txt` + `pip install -e .`

## 3. 구조
```
src/ism/        패키지 (io, metrics, 이후 motion/respiration/... 를 실제로 쓸 때 추가)
experiments/    expNNN_<이름>.py — 실험 하나 = 스크립트 하나, 실행하면 outputs/ 에 결과
scripts/        환경 점검, 데이터 다운로드, 데이터 구조 확인
tests/          pytest. 합성 데이터로 동작 검증 (실제 데이터셋 없이도 통과해야 함)
configs/        default.yaml(커밋) + local.yaml(개인 경로, 커밋 금지)
outputs/        figures / videos / logs / metrics — git 제외
docs/           DATASET, DECISIONS, EXPERIMENTS, PROGRESS, REFERENCES, METRICS
```

## 4. 명령어
```bash
python scripts/check_environment.py --save     # 환경 점검
python scripts/inspect_dataset.py <dir>         # 데이터 구조 확인 (가정 금지)
python -m pytest -q                             # 테스트
python experiments/exp001_xxx.py                # 실험 실행
```

## 5. 코딩 규칙
- Python 3.10+ 타입힌트, 함수 위주. **아직 안 쓰는 모듈·추상 클래스·빈 폴더를 미리 만들지 않는다.**
- 경로 하드코딩 금지 → `ism.config.load_config()` 사용
- 영상 프레임은 uint8 그대로 OpenCV로 처리. 무거운 반복은 벡터화
- 새 알고리즘 함수에는 합성 데이터 기반 테스트를 같이 추가
- 주석·docstring은 한국어 가능. 공식·파라미터 근거는 docstring에 적는다
- 성능 지표는 `ism.metrics`의 함수를 사용 (직접 다시 구현하지 않음). 정의: `docs/METRICS.md`

## 6. 데이터·보안 (반드시 지킴)
- 원본 영유아 영상·프레임·얼굴 crop을 **git에 커밋하지 않는다** (.gitignore 확인)
- 원본 영상/프레임을 **외부 API·웹 서비스에 업로드하지 않는다**
- 개인 식별·재식별 시도 금지. 보고서용 그림은 블러/스켈레톤/신호 그래프 위주
- **`sig_` 그림에는 프레임 금지.** git에 올릴 수 있는 그림은 `outputs/figures/sig_<step>_<내용>.png|svg`(신호·파형·스펙트럼·통계 그래프)와 `outputs/metrics/*.json`뿐이다. 영상 프레임·crop·오버레이가 한 픽셀이라도 들어간 그림은 `frame_*`/`overlay_*` 이름으로 저장해 계속 git 제외
- 데이터 이용약관이 불명확하면 다운로드·사용 전에 사용자에게 확인
- 데이터 구조를 **추측하지 않는다**: 실제 파일을 `inspect_dataset.py`로 확인 → `docs/DATASET.md`에 기록 → 그다음 로더 구현

## 7. 진행 방식
1. 구현 전에 기능의 목적과 작동 원리를 먼저 설명한다 (사용자가 원리를 배우는 게 목표)
2. 기술을 고를 땐 선택 이유와 대안을 말하고 `docs/DECISIONS.md`에 기록
3. 한 번에 하나의 기능만. 기능별로 독립 실행·테스트 가능하게
4. **실제로 실행해서 확인하지 않은 결과를 성공이라고 말하지 않는다.** 실행 로그/수치를 함께 보여준다
5. 실패한 실험도 `docs/EXPERIMENTS.md`에 원인과 함께 기록
6. 사용자 확인이 필요한 일: 대용량 다운로드, 패키지 설치, 시스템/환경변수 변경, 파일·데이터 삭제, **main 브랜치 merge**
7. **이슈 기반 흐름** (상세: `.claude/skills/issue-workflow/SKILL.md`, 저장소 `Flowba104/cv_final_InfantSafetyMonitoring`)
   - 모든 작업은 GitHub 이슈부터 시작한다. 이슈 본문은 목적 / 할 일 체크리스트 / 완료 기준
   - 라벨: `phase-0`~`phase-5` + 유형 `feat` `docs` `exp` `bug` `data`. Phase별 milestone에 연결
   - 브랜치: `<type>/<이슈번호>-<짧은이름>` (예: `feat/12-optical-flow`)
   - 커밋: 작고 자주, 이슈 번호 필수 (예: `feat: Farneback flow 추가 (#12)`)
   - PR 본문: 변경 요약 / 테스트 결과(실제 실행 출력) / 관련 문서 변경 / `Closes #N`
   - 실험 이슈는 결과 수치와 그림 경로를 이슈 코멘트로 남긴다
   - push 전에 매번 `git ls-files | Select-String '\.(mp4|avi|hdf5|h5|pt|pth|npy|zip)$'` → 출력이 비어 있어야 push
   - feature 브랜치 push와 PR 생성은 자동으로 한다. main merge는 사용자 승인 후에만 하고, 기본 방식은 merge commit(`gh pr merge --merge`)이다. main 직접 push는 금지한다 (최초 커밋 1회만 예외)

## 8. 문서 갱신 규칙
| 언제 | 갱신할 문서 |
|---|---|
| 작업 세션 끝 / 단계 전환 | `docs/PROGRESS.md` (완료, 진행 중, 다음 작업, 막힌 점) |
| 실험 1회 실행 | `docs/EXPERIMENTS.md` (조건, 수치, 해석, 실패 원인) |
| 라이브러리·알고리즘·파라미터 결정 | `docs/DECISIONS.md` |
| 데이터 구조·약관·다운로드 확인 | `docs/DATASET.md` |
| 논문·코드·데이터 참고 | `docs/REFERENCES.md` |
| 지표 추가·변경 | `docs/METRICS.md` + `tests/test_metrics.py` |
