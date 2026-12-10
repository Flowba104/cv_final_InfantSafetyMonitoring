@AGENTS.md

## Claude Code 전용 메모
- 세션 시작 시 `docs/PROGRESS.md`를 읽고 현재 단계와 다음 작업을 한 줄로 요약한 뒤 시작한다.
- 작업 유형별 절차는 `.claude/skills/`의 skill을 따른다:
  - 작업 시작·커밋·push·PR → `issue-workflow` (모든 작업의 바깥 틀)
  - 새 CV 기능 구현 → `cv-concept-first`
  - 데이터 폴더·HDF5 구조 파악 → `dataset-inspect`
  - 실험 실행·기록 → `run-experiment`
  - 성능 평가·비교표 → `evaluate-metrics`
  - 세션 마무리 → `session-handoff`
- 공통 규칙은 위 AGENTS.md가 우선. 여기에는 Claude 전용 내용만 추가한다.
