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
