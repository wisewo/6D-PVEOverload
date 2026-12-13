# 실험 결과 재현

[실행 계보](../docs/history/README.md) · [사전 계획](../docs/research/plan.md) · [결과와 RQ별 표](../results/README.md)

## 저장된 측정값으로 재발행

[환경](../docs/guides/environment.md)과 [복구](../docs/guides/assets.md)를 마친 후 저장소 루트에서 실행한다. `M1_ASSETS` 또는 `--assets`에 복구 루트를 지정한다. 출력은 기존 경로와 겹치지 않는 새 비공개 폴더를 선택한다.

```powershell
python experiments/replay.py --out ../private-replay
```

[재발행 코드](replay.py)는 복구된 `code/`의 Python 파일을 [SHA-256 목록](source.json)으로 검증하고 임시 폴더에서 사용한다. 네트워크, ClearML 제출, 학습을 요구하지 않는다.

1. 원본 `B/published/experiment_manifest.json`의 해시를 검사한다. A+ 체크포인트 manifest 54개 항목에서 전역 신경망 18개를 찾는다.
2. A-X의 native Day 5 예측 20개, 특성 2개와 서버 선정 근거로 그래프를 재구성한다. `B/evaluation/graph.json`과 352개 노드, 작업 검증 상태, 상위 계보를 대조한다.
3. 평가 단위별 `result.json`과 서버 통계 330개를 사용한다. 원본 발행 코드로 426행 매트릭스와 분석표·그림을 만든다. 기존 A-X 자료는 당시와 동일하게 복사한다.
4. 출력 `files`의 원본 대비 차이를 `byte_differences`로 표시한다. 차이가 있으면 오류로 종료한다. 차이가 없으면 manifest 자체도 대조한다. Matplotlib·폰트·OS 차이가 있을 때 표와 이미지의 차이를 따로 확인한다. 원본은 덮어쓰지 않는다.

재발행 폴더에는 승인 정보, 비공개 작업·서버 식별자, 전체 워크로드 표가 복원된다. 원격에 업로드하거나 이 저장소에 복사하지 않는다. [공개 사본 대조표](../results/manifests/publication.csv)로 배포본과 연결한다.

## 질문별 추적

[매트릭스](../results/tables/MODEL1_EXPERIMENT_MATRIX.csv)에서 `rq`, `study`, `dataset`, `model`, `seed`로 필터링한다. `node_key`가 있으면 `B/evaluation/units/<node_key>/result.json`과 그래프에서 상위 작업과 대응한다. 재사용 및 등가 조건 행은 `execution`과 `note`를 함께 읽는다. 매트릭스 행 수와 실행 작업 수는 다르다.

| 연구질문 | 재현에 쓰는 단계와 자료 |
|---|---|
| RQ1 | B2의 단일·다변량 조건. PatchTST 채널 독립성 등가 행 확인 |
| RQ2 | B1의 서버별 가중치, 전역 및 학습량 보정 조건. 선정은 Day 1–3 기준 |
| RQ3 | B3의 학습·평가 도메인과 pooled 조건. 학습 도메인 통계 유지 |
| RQ4 | B0의 A+3 전역 모델, A-X 예측 20개, B-M1의 OLS 2개. 단일 seed 실행과 표 집계를 구별 |
| RQ5 | B4 이력 6·12·24·48 및 보조변수 실험. 이력 비교는 공통 표본 기준 |
| RQ6 | `study_results/ax/published`의 정규화·구조 ablation과 가설별 통계 재사용 |
| RQ7 | A-X 워크로드 구간·특성과 B5의 OLS 구간별 표를 함께 추적 |
| B5 | 6시점별 및 피크 오차와 [Day 4 번들](../docs/guides/handoff.md) |

B-M1 비교는 원래의 서버 단위 paired bootstrap 4,999회, 95% 구간, family별 Holm 보정을 사용한다. 신규 실험을 추가하지 않고 `options`의 세 선택 조건을 모두 끈 당시 상태를 유지한다.

## 전체 연구를 다시 수행하려면

아래는 과거 분산 실행 절차다. 전용 ClearML 환경, 승인된 작업·큐, 원본과 같은 v1.6 등록 데이터 및 아티팩트 접근이 필요하다. 백업에 담긴 로컬 파일만으로 당시 원격 작업 ID나 서버 상태가 생성되지는 않는다. 먼저 [단계별 원본 SHA](../docs/history/README.md)를 각각 독립 복제본에서 확인한다. 루트의 파일명, 설정, 상대경로와 작업 디렉터리를 유지한다.

1. Phase A의 `experiment-v2`에서 `experiment_config.yaml`과 `requirements_v2.txt`를 사용한다. `orchestrator.py`가 탐색·확정·A4 재학습을 조정한다. `results_v2/<commit>-<config hash>/`의 상태와 승격 파일이 후속 입력이다.
2. A+ 시점의 `phase-ax`에서 `study_controller.py dry-run`으로 계획을 확인한다. `plus --phase-a <A 실행 폴더> --output <연구 폴더>`가 A+1–3 및 `plus/checkpoint_manifest.json`을 만든다. A-X 시점으로 분리한 복제본의 `study_controller.py ax --output <연구 폴더>`가 같은 상위 결과를 검증하고 `ax/`에 분석·예측·선정 기록을 작성한다.
3. B-M1 실행 SHA의 `phase-b-m1`에서 `bm1_controller.py dry-run --plus-root <연구 폴더>/plus --ax-root <연구 폴더>/ax`로 계획을 확인한다. 전체 실행은 별도 승인된 계획 digest를 `run --approved-plan`에 제공해야 한다. 원본 제어기는 브랜치 이름, 깨끗한 작업 폴더와 원격 HEAD를 검사하므로 현재 원격 끝점과 다른 과거 SHA에서는 차단될 수 있다. 승인 검사를 우회하지 않는다.
4. B-M1 워커 실행과 최종 발행은 서로 다른 커밋이다. 기존 자료를 확인할 때는 위 오프라인 재발행을 사용한다. 분산 작업 재실행이나 원래 출력 폴더의 교체가 필요 없다.

과거 테스트 10개 파일의 원형을 확인하려면 복구한 Git에서 `phase-b-m1`을 별도 경로로 복제하고 `73724fe`인지 확인한다. 원본 테스트는 과거 정책 모듈도 불러온다. Windows CPU에서 재검증하려면 릴리스의 분석·테스트 의존성을 설치한 별도 검증 환경에 `python -m pip install lightgbm==4.6.0`을 추가하고 원본 복제본에서 `python -m pytest -q`를 실행한다. 일반 예측에는 LightGBM이 필요 없다. Git 이력이 없는 `code/` 단독 사본에서는 HEAD를 조회하는 세 테스트가 실패한다.
