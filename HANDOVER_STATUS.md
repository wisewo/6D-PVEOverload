# 6D-PVEOverload 인수인계 복구 및 진행 기록

**기록 시각**: 2026-12-12 07:28 KST  
**작업 worktree**: `C:\Users\ghwo1\.codex\worktrees\phase-ax\wisewo-6D-PVEOverload`  
**브랜치**: `phase-ax`

---

## 1. 실행 SHA 및 계보

| 구분 | Commit SHA | 비고 |
|---|---|---|
| 원본 Phase A 입력 | `97c2c61032050418bdbaee0d0273adeb33df7d17` | 360건 완료, 읽기 전용 입력 (미변경) |
| Phase A+ 고정 실행 | `c523a60835fd0c2a378ada1cd7b52e3b1d0a7245` | Token `9d086430cc67d061ea9110638a1e83cf42f1e1dbbc6622e57244019f6781c735` (완료·미변경) |
| 인수인계 시점 A-X 구현 | `17710c136ad4ed51555b00665623fc3028ca65ec` | 조상 커밋 보존 |
| **A-X 복구 및 고정 실행** | **`41ce36a09e0ff1f95a3395c11b9412a13c7587aa`** | Token `c389eddca4906cba4ff12dd116d866c8bdbfa11dd014b5d8ebfdf8e44db79f4c` (`study_results/ax/run.json` 고정) |

기존 Phase A 및 A+의 결과 파일, 체크포인트, Manifest, 백업, 커밋 계보는 일절 변경하지 않았으며 `phase-ax` 브랜치에 일반 fast-forward 푸시만 수행했습니다.

---

## 2. 장애 원인 및 복구 내용

### 발생 장애
- **Phase A+ 완료**: `2026-12-12 06:04:52 KST`에 총 367건(`smoke` 2 + `A+1` 218 + `A+2` 96 + `A+3` 51, 실패·재시도 0건) 완료 및 `study_results/plus/checkpoint_manifest.json` 생성.
- **A-X 종료**: 직후 `06:05:10 KST`에 A-X Controller가 `ax_runner.py:34`에서 `ValueError: A+ promotion graph changed` 예외로 종료 (`study_results/ax.err.log`). A-X ClearML Task는 0건 제출 상태였음.

### 원인 분석
- 실제 A+ 실행기(`study_controller.py:123-127`)는 `smoke`를 별도 실행한 뒤 `previous = []`로 초기화하고 `A+1 → A+2 → A+3`을 실행함.
- 반면 검증기(`ax_runner.py:30-48`, `verify_manifest`)는 `("smoke", "A+1", "A+2", "A+3")`를 단일 루프로 돌면서 `smoke` 종료 직후에도 `previous = [r for r in results.values() if "job" in r]`를 대입함.
- 이로 인해 `A+1` 그래프 재계산 시 `smoke` 대상 2개 그룹(`alibaba/lstm` 12건, `borg/lightgbm` 12건 — 총 24건)의 `job.parents`가 기존 Phase A 부모 대신 smoke Task ID로 덮어씌워져 저장된 `A+1/graph.json`과 불일치가 발생함.

### 적용한 최소 수정 (`41ce36a09e0ff1f95a3395c11b9412a13c7587aa`)
- `ax_runner.py`: `previous = [r for r in results.values() if "job" in r]`를 `if name != "smoke":` 블록 내부로 이동(1줄 수정). 무결성 검증 조건은 우회하거나 완화하지 않음.
- `tests/test_ax.py`: `test_verify_manifest_ignores_smoke_as_a_plus_1_parent` 회귀 테스트 추가 (`smoke → A+1` 경계, `A+3`/`A4` 혼합 manifest 검증, `A+1/graph.json` 변조 시 `ValueError` 거부 확인).

---

## 3. 검증 결과

1. **Phase A+ 완료 무결성 검증**
   - `study_results/plus/checkpoint_manifest.json` (`SHA-256: e0ededa129336fbbf7d39c9615047fae12c349f7c2ed7144e6fe2e4f0bbc2f4f`)
   - 54개 모델·데이터셋·seed 항목 확인: **`origin=A+3` 51건**, **`origin=A4` 3건**(`alibaba/nlinear` 3 seeds: `20261209`, `20261210`, `20261211`).
   - 디스크 `forecast.pt` 체크포인트 54/54 SHA-256 일치.
   - 4개 단계 백업(`smoke.zip`, `A+1.zip`, `A+2.zip`, `A+3.zip`) SHA-256 및 원본 Phase A(360건) 계보 일치.
2. **테스트 및 코드 검증**
   - `pytest`: **64 passed in 24.13s** (신규 회귀 테스트 포함).
   - 실제 `study_results/plus` 대상 `ax_runner.verify_manifest()`: **PASSED**.
   - `git diff --check`: 통과.
3. **A-X 재개 및 진입 확인**
   - 재개 직전 재확인: 중복 Controller 0건, 기존 A-X ClearML Task 0건, `origin/phase-ax == HEAD == 41ce36a09e0ff1f95a3395c11b9412a13c7587aa`, clean tree.
   - A-X Controller 시작: `2026-12-12 06:31:11 KST` (PID `37140` → 자식 `35052`, `study_results/ax/waiting.json` `status: "running"`).
   - `ax_smoke` 완료 검증: `06:36:04 KST` **verified** (ClearML Task `9cbda9e3d2bf4ceca420926825b335d0`, Worker `lab-pc-09` RTX 5070, 21개 모델·변형 forward/backward 통과, `study_results/ax/smoke/backups/smoke.zip` `SHA-256: 1de35408c5e25411015f3852358306b087ad1dbdda0e3302674e6f5b7f256724`).
   - `ax/evaluation` 본실험 진입 및 정상 진행: `06:36:04 KST` 진입 및 248건 그래프 고정. `07:28:21 KST` 기준 **107/248 verified** (`ax_features` 2/2, `ax_train` 54/90 + 15 실행·21 대기, `ax_predict` 51/148 + 2 실행·1 큐·94 대기, `ax_analysis` 6 대기, `ax_compare` 2 대기; `halt: null`, 18슬롯 정상 가동).

---

## 4. 남은 작업 및 주의사항

1. **A-X 본실험 자동 진행 (`study_results/ax/evaluation/`, 총 248건)**
   - 구성: `ax_features` 2건(CPU) + `ax_train` 90건(GPU) + `ax_predict` 148건(GPU 138 · CPU 10) + `ax_analysis` 6건(CPU) + `ax_compare` 2건(CPU).
   - 완료 시 확인 대상:
     - `study_results/ax/waiting.json` (`status: "complete"`)
     - `study_results/ax/published/experiment_manifest.json` 및 발행 파일 체크섬
     - `study_results/ax/backup_receipt.json` 및 `study_results/ax/backup.zip` SHA-256
2. **Phase B·C 승인 대기 (미승인)**
   - A-X 완료 후 `study_results/ax/published/phase_bc_plan.json`의 작업 수, CPU/GPU 배치, 서버 수, 기존 계획 대비 변경사항, 승인 해시를 보고.
   - 별도 사용자 승인 전까지 `bc_from_plus.py` 실행 및 B·C Task 제출 금지.
3. **Controller 운영 참고**
   - A-X Controller(PID `37140`/`35052`)는 현재 Antigravity 세션의 백그라운드 태스크로 실행 중임. 만약 프로세스가 종료된 경우에만 동일 worktree·venv에서 `python -u study_controller.py ax`로 재개하며, `study_results/ax/run.json`에 고정된 `41ce36a09e0ff1f95a3395c11b9412a13c7587aa`와 기존 검증된 Task를 그대로 이어받음.
