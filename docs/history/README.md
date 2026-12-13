# 연구 이력과 원본 코드 찾기

[파일별 원장](migration.csv) · [실험 재현](../../experiments/README.md) · [실행 manifest](../../results/manifests/experiment_manifest.json)

## 계보

이 브랜치의 `Model 1 Release`는 공개용 정리 작업의 공통 작성자 표시명이다. 연구 기여자나 실험 수행자를 식별할 때는 아래 원본 커밋과 연구 기록을 확인한다.

`main`, `final-evaluation-v1`, `experiment-v2`, `post-phase-a`, `phase-ax`의 기준 시점 끝 커밋은 모두 `phase-b-m1`에 포함된다. `model1-release`의 시작점은 `73724fe0307299a5cffda80f142c0a7e25481135`다. 추가 병합 없이 분리했다. `model1-initial`은 분기돼 있다. 그 브랜치에만 남은 `submit_allocation_router.py`는 `3f530b1fd8fa9f97e04c7e0ca41f9053353c7e77`에 보존한다. 단일 브랜치 복제에는 이 분기 커밋이 없을 수 있다.

| 시점 | 원본 SHA | 확인할 파일과 역할 |
|---|---|---|
| Phase A | `97c2c61032050418bdbaee0d0273adeb33df7d17` | `experiment_config.yaml`, `orchestrator.py`, `EXPERIMENTS_V2.md`, `train_model1_v2.py` |
| A+ | `c523a60835fd0c2a378ada1cd7b52e3b1d0a7245` | `study_plan.py`, `study_controller.py`, `MODEL_SELECTION_RATIONALE.md`. 탐색·확정과 재학습 |
| A-X | `41ce36a09e0ff1f95a3395c11b9412a13c7587aa` | `ax_runner.py`, `ax_models.py`, `ax_features.py`, `ax_statistics.py`, `bc_from_plus.py`. 선정 계보 검증 수정 포함 |
| B-M1 실행 | `673d0c6d0edcd05178cb58dfb198859f3d73e15a` | `bm1_plan.py`, `bm1_worker.py`, `bm1_metrics.py`. 평가·전달 |
| 발행 | `73724fe0307299a5cffda80f142c0a7e25481135` | `bm1_report.py`, `bm1_controller.py`, `HANDOVER_STATUS.md`. 비용 표와 최종 그림 |

[원장](migration.csv)의 `source_revision`은 실제 파일을 조회할 스냅샷이고 `blob`은 내용 식별자다. 실행 시점은 위 표에 따른다. 원장의 기존 94개 경로와 초기 분기 1개를 모두 조회할 수 있다. `ISOLATE`는 원래 import와 작업 종속성까지 Git에서 보존하는 방식이다. `EXCLUDE`도 원본 커밋을 유지한다.

[전체 백업 복구](../guides/assets.md) 후 복구된 Git 객체에서 조회하는 예다.

```powershell
git -C "$env:M1_ASSETS/repo.git" show 73724fe:MODEL_SELECTION_RATIONALE.md
git -C "$env:M1_ASSETS/repo.git" cat-file -t 3f530b1:submit_allocation_router.py
```

과거 분산 실행 문서의 운영 정보는 내부에서만 확인한다. 기존 `MODEL1_SETUP.md`와 `DATA_SETUP.md`는 초기 버전 기록이다. 현재 일반 실행은 [README](../../README.md), 실험 확정 내역은 [결과 문서](../../results/MODEL1_FINAL_RESULTS.md)를 따른다.

## 의존성을 보존한 이유

- Phase A의 모델 정의와 학습 루프가 A+3의 정규화, 고정 예산, 가중치 이름을 결정한다. `model_registry.py`의 과거 후보 7종과 `ax_models.py`의 변형은 원래 스냅샷에서 함께 복구한다. `model1-v1` 및 과거 트리 체크포인트에는 당시 로더가 필요하다.
- `bm1_worker.py`는 `study_worker`의 검증과 `post_worker`의 공통 실행 경로에 연결된다. `post_worker`와 `post_policy`는 `model2_core` 등을 참조한다. 이 경로는 `post_dag`, `post_artifacts`, `post_review`, `post_plan.yaml`과 함께 원래 폴더 구조로 격리했다. 로컬 예측 패키지는 팀의 정책 코드를 불러오지 않는다.
- A-X 보고서의 후속 계획은 당시 시점의 기록이다. `M1_ASSETS/study_results/ax/published/phase_bc_plan.json`의 `plan.eligible`이 B-M1의 서버 선정 근거다. 승인 정보와 서버 목록은 비공개로 유지한다. 실제 B-M1의 작업 수는 [실험 매트릭스](../../results/tables/MODEL1_EXPERIMENT_MATRIX.csv)와 실행 그래프에서 확인한다.
- 초기 Model 2 파일럿 다운로드 오류 기록은 최종 Day 4 전달과 별개다. 관련 정책이나 작업 상태는 변경하지 않는다.
