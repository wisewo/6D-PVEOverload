# 6D-PVEOverload 인수인계 및 Phase B-M1 완료 기록

- **기록 시각**: 2026-12-13 01:55 KST
- **작업 worktree**: `C:\Users\ghwo1\.gemini\antigravity\scratch\phase-b-m1\wisewo-6D-PVEOverload`
- **브랜치**: `phase-b-m1`

---

## 1. 전체 실행 계보 (Git SHA 및 Token)

| 단계 | 브랜치 | Commit SHA | Token / Approval Digest | 상태 |
|---|---|---|---|---|
| Phase A (360건) | `experiment-v2` | `97c2c61032050418bdbaee0d0273adeb33df7d17` | `bfedaedd...` | 완료·읽기 전용 보존 |
| Phase A+ (367건) | `phase-ax` | `c523a60835fd0c2a378ada1cd7b52e3b1d0a7245` | `9d086430cc67d061ea9110638a1e83cf42f1e1dbbc6622e57244019f6781c735` | 완료·54 체크포인트 검증 |
| Phase A-X (249건) | `phase-ax` | `41ce36a09e0ff1f95a3395c11b9412a13c7587aa` | `c389eddca4906cba4ff12dd116d866c8bdbfa11dd014b5d8ebfdf8e44db79f4c` | 완료·11 발행 파일 검증 |
| **Phase B-M1 원격 실행 (354건)** | **`phase-b-m1`** | **`673d0c6d0edcd05178cb58dfb198859f3d73e15a`** | **`b9cc2c3e384f8cc7a2b7c22c957697b942f2e22b524c3eba38375be37d95a015`** | **완료·354/354 verified** |
| Phase B-M1 보고서/그래프 로컬 재발행 | `phase-b-m1` | 본 커밋 (`bm1_report.py`, `bm1_controller.py`, `MODEL1_FINAL_RESULTS.md`, `HANDOVER_STATUS.md`) | 원격 재실행 0건 (`republish` 전용) | 완료·30/30 파일 검증 |

기존 `experiment-v2`, `post-phase-a`, `phase-ax` 브랜치와 `results_v2/`, `study_results/` 산출물 및 팀원 `6D-PVEOverload/Model2` 작업은 일절 변경하지 않았습니다.

---

## 2. Phase B-M1 실행 및 무결성 검증 결과

- **ClearML 프로젝트 / 큐**: `6D-PVEOverload/Phase-B-M1` / `lab-poc` (`--parallelism 18`, 총 벽시계 시간 **9시간 35분 44초**)
- **작업 완료 현황**: **354 / 354건 `completed` 및 `verified` (실패 0건, 재시도 0건, `halt: null`)**
  - `smoke`: `bm1_smoke` 2/2 (`1 GPU + 1 CPU`)
  - `evaluation`: `bm1_mlr` 2, `bm1_local_mlr` 2, `bm1_local_neural` 90 (200서버 × 3모델 × 3 seeds = 1,800 Local 신경망), `bm1_train_eval` 214, `bm1_cross` 20, `bm1_m2_export` 22, `bm1_peak_analysis` 2
- **단계 백업 무결성**: `smoke/backups/` 1개 + `evaluation/backups/` 8개 전량 SHA-256 일치
- **최종 발행 무결성 (`bm1_results/b9cc2c3e.../published/`)**:
  - `experiment_manifest.json` SHA-256: `9ec6aa57ae488c693a9e743a1c65091201412662e57ecf1443ab8f344c80ea12`
  - 발행 파일 **30 / 30개** SHA-256 100% 일치 (누락 0, 불일치 0)
  - `backup.zip` (`928.42 MB`, 46 entries) SHA-256: `95566b62a92d0fda7a438fa130a634ff570934c25fe99ac0caf76d3489e543f1` (`zipfile.testzip()` CRC 오류 0)
  - `backup_receipt.json`과 `backup.zip` 및 `experiment_manifest.json` 해시 일치
- **체크포인트 및 Model 2 전달 자산**:
  - 검증 체크포인트 총 **234개** (`checkpoints_index.json`: 재사용 A+3 18개 + 신규 B-M1 `forecast.pt` 216개)
  - Model 2 Day 4 (`m2_train`) 표준 예측 번들 **22개** (`m2_exports_index.json`, `m2_interface.M2ForecastBundle` 11개 필수 필드 호환)
- **코드 테스트**: `pytest` **76 passed, 2 subtests passed** (0 failures, 0 warnings), `data_pipeline.py` 미변경.

---

## 3. 주요 산출물 경로

- 사전 감사: `MODEL1_STATUS_AUDIT.md`
- 최종 연구 계획: `MODEL1_FINAL_RESEARCH_PLAN.md`
- 실험 매트릭스(426행): `MODEL1_EXPERIMENT_MATRIX.csv`
- 최종 결과 보고서: `MODEL1_FINAL_RESULTS.md` 및 `bm1_results/b9cc2c3e384f8cc7a2b7c22c957697b942f2e22b524c3eba38375be37d95a015/published/MODEL1_FINAL_RESULTS.md`
- 발행 CSV·인덱스·그래프(8종 220-DPI PNG)·재사용 A-X: `bm1_results/b9cc2c3e384f8cc7a2b7c22c957697b942f2e22b524c3eba38375be37d95a015/published/`
- 최종 검증 백업: `bm1_results/b9cc2c3e384f8cc7a2b7c22c957697b942f2e22b524c3eba38375be37d95a015/backup.zip`

---

## 4. 미실행 선택 실험 및 후속 안내

- 선택 플래그 3종(`--opt-b1-exact-matched-neural`, `--opt-b3-pooled-matched-borg`, `--opt-b5-day6-export`)은 계획대로 비활성화 상태로 유지했습니다.
- 기존 Phase B/C(`phase_bc_plan.json`, Oracle/Router/Allocation/Quantile Regression) 및 Model 2 구현은 본 범위에서 제외되었으며 실행하지 않았습니다.
- Model 2 담당자는 `m2_exports_index.json`과 `m2_interface.M2ForecastBundle`을 통해 Day 4 (`m2_train`) 22개 표준 예측 번들을 바로 연계할 수 있습니다.
