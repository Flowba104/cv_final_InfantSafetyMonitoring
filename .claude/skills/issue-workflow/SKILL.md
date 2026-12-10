---
name: issue-workflow
description: 새 작업(기능, 실험, 문서, 버그, 데이터)을 시작하거나 커밋·push·PR을 만들 때 사용. 이슈 생성 → 브랜치 → 작은 커밋 → 데이터 파일 검사 → push → PR → (사용자 승인 후) merge 순서를 따른다.
---

# 이슈 기반 작업 흐름

저장소: `Flowba104/cv_final_InfantSafetyMonitoring` (**public**이므로 데이터 파일 검사를 절대 생략하지 않는다)

## 0. 사전 확인
- `gh auth status`로 로그인 상태를 확인한다. 로그인이 안 되어 있으면 명령어(`gh auth login`)만 알려주고 멈춘다.

## 1. 이슈부터 시작
모든 작업은 이슈가 있어야 시작한다. 이미 있는 이슈면 번호를 확인만 한다.

```powershell
gh issue create --title "<제목>" --label "phase-N,<type>" --milestone "Phase N · <이름>" --body-file <본문.md>
```

본문 템플릿:
```markdown
## 목적
<왜 하는가, 1~3줄>

## 할 일
- [ ] ...
- [ ] ...

## 완료 기준
- <실행해서 확인할 수 있는 조건. 예: pytest 통과, 그림 파일 생성, MAE 수치 기록>
```

### 라벨
| 종류 | 라벨 |
|---|---|
| 단계 | `phase-0` ~ `phase-5` (하나만) |
| 유형 | `feat` 기능 · `docs` 문서 · `exp` 실험 · `bug` 버그 · `data` 데이터 확보·구조 (하나 이상) |

### Milestone (Phase별)
`Phase 0 · 기반`, `Phase 1 · 데이터 확보`, `Phase 2 · 데이터 분석`, `Phase 3 · Baseline`, `Phase 4 · 확장`, `Phase 5 · 통합·평가`

## 2. 브랜치
`<type>/<이슈번호>-<짧은이름>`, type은 유형 라벨과 같다.
```powershell
git switch main; git pull
git switch -c feat/12-optical-flow
```

## 3. 커밋: 작게, 자주, 이슈 번호는 반드시 붙임
```
feat: Farneback flow 추가 (#12)
docs: DATASET.md에 HDF5 구조 기록 (#5)
exp: exp001 ROI 비교 결과 (#14)
```
- 접두사는 `feat` / `docs` / `exp` / `fix` / `data` / `test` / `chore` 중에서 쓴다
- 하나의 커밋에는 논리적 변경 하나만 담는다. 테스트가 깨진 상태로 커밋하지 않는다

## 4. push 전 데이터 파일 검사 (매번)
```powershell
git ls-files | Select-String '\.(mp4|avi|hdf5|h5|pt|pth|npy|zip)$'
```
- 출력이 **비어 있어야만** push한다
- 하나라도 나오면 push를 중단하고 `git rm --cached <파일>`로 추적을 해제한다. `.gitignore`를 보강한 뒤 사용자에게 알린다
- `outputs/`, 얼굴 crop, 프레임 이미지가 추적되고 있지 않은지도 `git status`로 같이 본다

## 5. push와 PR (자동으로 진행)
feature 브랜치 push와 PR 생성은 사용자 확인 없이 진행한다.
```powershell
git push -u origin <브랜치>
gh pr create --base main --title "<type>: <요약> (#N)" --body-file <pr.md>
```

PR 본문 템플릿:
```markdown
## 변경 요약
- ...

## 테스트 결과
<실제로 실행한 명령과 출력을 그대로 붙인다. 예: python -m pytest -q → 21 passed in 0.71s>

## 관련 문서 변경
- docs/... (없으면 "없음")

Closes #N
```
- 테스트 결과에는 **실제로 실행한 출력만** 넣는다. 실행하지 않았으면 "미실행"이라고 쓴다

## 6. 실험 이슈 (`exp`)
실험을 실행할 때마다 이슈에 코멘트로 결과를 남긴다 (`run-experiment` skill과 함께 쓴다).
```powershell
gh issue comment <N> --body-file <comment.md>
```
코멘트에는 조건(PARAMS), 주요 수치(`outputs/metrics/...` 경로 포함), 그림 경로(`outputs/figures/...`), 한 줄 해석을 쓴다.
그림에는 원본 영유아 프레임을 넣지 않는다. 경로만 남기고, 첨부한다면 신호 그래프나 블러 처리한 이미지만 쓴다.

## 7. main merge: 사용자 승인 후에만
- PR 링크와 테스트 결과를 보여주고 "merge할까요?"라고 묻는다
- **기본 방식은 merge commit** (`--merge`). squash나 rebase는 사용자가 따로 지시할 때만 쓴다 (D010)
  - 이유: 이슈 번호가 붙은 작은 커밋들을 main 이력에 그대로 남기고, PR 단위 경계는 merge 커밋으로 표시한다
- 승인을 받으면 아래 순서로 진행한다. feature 브랜치에 있는 채로 merge하면 로컬 브랜치가 삭제되지 않으므로, 먼저 main으로 전환한다
  ```powershell
  git switch main
  gh pr merge <N> --merge --delete-branch   # 원격 브랜치 삭제
  git pull
  git fetch --prune
  git branch -d <브랜치>                     # 로컬 브랜치 삭제 (이미 지워졌으면 생략)
  git log --oneline --graph -5              # merge 커밋 확인
  ```
- **main 브랜치에 직접 push하지 않는다** (예외는 저장소 최초 커밋 "Phase 0 스캐폴드" 1회뿐)

## 8. 마무리
- PR merge로 이슈가 자동으로 닫혔는지 확인한다. 닫히지 않았으면 `gh issue close <N> --comment "<요약>"`
- 이슈의 할 일 체크리스트를 실제 진행 상황에 맞게 갱신한다
