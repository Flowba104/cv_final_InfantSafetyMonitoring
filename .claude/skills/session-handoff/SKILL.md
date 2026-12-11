---
name: session-handoff
description: 작업 세션을 마무리하거나 사용자가 "정리해줘", "오늘 여기까지", "다음에 이어서" 라고 할 때 사용. 다음 세션(Claude Code 또는 Codex)이 바로 이어갈 수 있게 문서를 갱신하고 커밋을 제안한다.
---

# 세션 마무리

1. `git status`와 `git diff --stat`으로 이번 세션의 변경 사항을 파악한다
2. `python -m pytest -q`를 실제로 실행하고 결과를 기록한다 (실패하면 실패한 대로 기록)
3. `docs/PROGRESS.md` 갱신:
   - **현재 Phase**와 완료 체크
   - **이번 세션에 한 일** (사실만, 파일 경로 포함)
   - **다음 작업** 1~3개 (바로 시작할 수 있을 만큼 구체적으로)
   - **막힌 점, 사용자 확인이 필요한 질문**
4. 이번 세션에서 결정한 것 → `docs/DECISIONS.md`, 실행한 실험 → `docs/EXPERIMENTS.md`가 빠졌는지 확인
5. `issue-workflow` skill에 따라 정리한다:
   - 남은 변경은 현재 이슈 번호를 붙여 커밋한다 (`docs: PROGRESS 갱신 (#N)`). main 브랜치에서는 커밋하지 않는다
   - 데이터 파일 검사(`git ls-files | Select-String '\.(mp4|avi|hdf5|h5|pt|pth|npy|zip)$'`) 출력이 비어 있으면 feature 브랜치를 push하고, PR이 없으면 만든다
   - 이슈의 할 일 체크리스트를 진행 상황에 맞게 갱신하고, 실험 이슈에는 결과 코멘트가 남았는지 확인한다
   - **main merge는 하지 않는다.** 열린 PR 링크를 보여주고 merge 여부를 사용자에게 묻는다
5-1. **세션 종료 전 반드시 push한다.** 작업 중인 feature 브랜치에 커밋이 남아 있으면 끝내지 않는다
   - `git status -sb`에 `ahead`가 없고, `git ls-remote --heads origin <브랜치>`에 브랜치가 보이는지 확인
   - 이유: 여러 기기(데스크톱·노트북)에서 작업한다. push하지 않은 커밋은 다른 기기에서 보이지 않고, 같은 작업을 다시 하면 충돌이 난다 (2026-12-11 Step 2 브랜치 유실 사례)
   - 아직 미완성이어도 push한다. PR은 draft로 둔다 (`gh pr create --draft`)
6. 사용자에게 세 줄로 요약한다: 한 일 (이슈/PR 번호 포함) / 다음 할 일 (다음 이슈 번호) / 필요한 결정
