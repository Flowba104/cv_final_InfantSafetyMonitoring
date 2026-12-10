---
name: dataset-inspect
description: AIR-400/AIR-125 등 데이터셋 폴더, 영상, HDF5 라벨의 실제 구조를 확인하거나 데이터 로더를 만들기 전에 사용. 구조를 추측하지 않고 실제 파일로 확인한 뒤 문서화한다.
---

# 데이터셋 구조 확인 → 로더

## 원칙
- README나 논문에 적힌 내용과 실제 파일이 다를 수 있다. **실제 파일이 기준.**
- 원본 영상과 프레임은 외부로 보내지 않는다. 확인은 로컬 스크립트로만 한다.
- 다운로드가 필요하면 먼저 약관을 확인하고(`docs/DATASET.md`) 사용자에게 승인받는다. 처음엔 샘플만 받는다.

## 절차
1. `python scripts/inspect_dataset.py <dataset_dir> --max-videos 5 --max-h5 5`
2. 결과(`outputs/logs/inspect_*.md`)에서 확인할 것:
   - 폴더 규칙: 피험자/세션 ID, 영상과 라벨의 위치 (AIR-125는 같은 폴더, AIR-400은 `out/` 하위 폴더라고 알려져 있음 → 실제로 확인)
   - 영상: 해상도, FPS, 길이, RGB/IR 구분 방법
   - HDF5: key 이름, shape, dtype, 샘플링 주파수(attrs?), 값 범위 → 파형인지 RR 값인지 판단
   - **영상 ↔ GT 대응**: 파일명 매칭 규칙, 길이 비교(GT 샘플 수 / GT fs ≈ 영상 프레임 수 / 영상 fps ?)
3. 애매한 점은 추측하지 말고 사용자에게 질문 목록으로 정리한다
4. `docs/DATASET.md`의 "실제 구조" 섹션 갱신 (확인 날짜 포함)
5. 그다음 로더 구현: `src/ism/io/air.py`
   - `list_samples(root) -> list[Sample]` (video_path, label_path, subject, dataset)
   - `load_gt(label_path) -> (signal, fs)`
   - AIR-125와 AIR-400의 피험자 ID는 서로 다른 아이다 → `dataset` 필드로 구분
   - 테스트: 임시 폴더에 가짜 mp4/hdf5를 실제 구조대로 만들어 검증
6. 피험자 단위로 split (같은 아이가 train/test에 섞이지 않게). 결정 이유를 DECISIONS에 기록
