# Model 1 기존 실험 및 자산 감사 보고서 (Phase B-M1 사전 감사)

**감사 일시**: 2026-12-12 21:10 KST  
**감사 범위**: 로컬 저장소, Git worktree/브랜치, ClearML 프로젝트·큐·Worker, `preprocessed-v1.6` Parquet 스키마 및 로컬 캐시, Phase A/A+/A-X 실제 실행 산출물 및 체크섬  
**원칙**: 문서에 기록된 계획과 실제 실행·검증 완료 결과를 엄격히 구분하며, 기존 브랜치·결과물·Model 2 실험을 일절 수정하지 않음.

---

## 1. Git 저장소·브랜치·Worktree 및 실행 계보

| Worktree / 브랜치 | 경로 | HEAD SHA | 상태 | 용도 및 보호 여부 |
|---|---|---|---|---|
| `experiment-v2` (메인) | `C:\Users\ghwo1\Desktop\ml-project\wisewo-6D-PVEOverload` | `97c2c61032050418bdbaee0d0273adeb33df7d17` | clean | 원본 Phase A(360건) 결과(`results_v2/`) 보관 — **읽기 전용 보호** |
| `post-phase-a` | `C:\Users\ghwo1\.codex\worktrees\post-phase-a\6D-PVEOverload` | `a429d16928a688ff4bb878a6988653b9c1f94770` | 보존 | 기존 Post-A 참조 코드 (실행 이력 없음) — **읽기 전용 보호** |
| `phase-ax` | `C:\Users\ghwo1\.codex\worktrees\phase-ax\wisewo-6D-PVEOverload` | `494101c911d68f33ca42d4dfc3777fd3bddde621` | clean | Phase A+(`c523a608...`) 및 Phase A-X(`41ce36a0...`) 완료 결과(`study_results/`) 보관 — **읽기 전용 보호** |
| **`phase-b-m1` (신규 격리)** | `C:\Users\ghwo1\.gemini\antigravity\scratch\phase-b-m1\wisewo-6D-PVEOverload` | `phase-ax`에서 분기 | 신규 | **Phase B-M1 전용 브랜치·worktree·`bm1_results/` 네임스페이스** |

---

## 2. ClearML 프로젝트·큐·Worker 현황 (실측)

- **Queue**: `lab-poc` (ID: `bafa6d0f316d438da1d42c1f73f9a253`, 대기 0건)
- **온라인 Worker**: 총 **18대** (`lab-pc-01` ~ `lab-pc-18`, RTX 5070 12GB)
- **팀원 Model 2 프로젝트 활성 확인 (`6D-PVEOverload/Model2`)**:
  - 감사 시점에 `lab-pc-02`, `12`, `15`, `16`, `18` **5대**에서 Model 2 작업(`m2-v17-*-itransformer-native-*-val`)이 실행 중, **13대 유휴**.
  - Phase B-M1은 전용 프로젝트 **`6D-PVEOverload/Phase-B-M1`**로 완전 격리하며, Model 2 작업을 중단·수정하지 않고 `--parallelism` 옵션(기본 18, 공유 시 12–13 조절 가능)을 제공.
- **기존 실험 완료 기록**:
  - `6D-PVEOverload/Experiments-v2`: Phase A 360건 완료(`results_v2/97c2c610...-bfedaedd5db8/`).
  - `6D-PVEOverload/Phase-Plus-AX`: 총 **616 / 616건 `completed`** (실패 0, 재시도 0).
    - Phase A+: **367건** (`smoke` 2 + `A+1` 218 + `A+2` 96 + `A+3` 51; 학습 361건, 기준선 4건, Smoke 2건).
    - Phase A-X: **249건** (`ax_smoke` 1 + `evaluation` 248: `ax_features` 2, `ax_train` 90, `ax_predict` 148, `ax_analysis` 6, `ax_compare` 2).
  - **기존 Phase B / Phase C**: `study_results/bc/`, `post_results/` 모두 미존재, ClearML 제출 **0건** (문서상 계획 `phase_bc_plan.json`만 발행되어 있으며 미실행 상태).

---

## 3. `preprocessed-v1.6` 데이터셋 실측 감사 (`dc52fbf80e964b7da2097d73d233b757`)

### 3.1 학습 단위 및 분할 구조 (누출·타당성 검증)
- **실제 학습 단위**: 서버 집계 시계열이 아닌 **물리 서버에 속한 개별 워크로드(Task) 연속 세그먼트 창** `(server_id, task_id, segment_id, window)`. (`server_values.npy`는 Model 2 서버 용량 문맥 전용.)
- **날짜 범위**: 총 **6일** (`window 0..1727`, 5분 간격, 일당 288창). **신규 미사용 Day 7+는 존재하지 않음.**

| 분할 | 날짜 | Window 범위 | Alibaba (`h=24→6` 창) | Borg (`h=24→6` 창) | 기존 사용 이력 |
|---|---|---|---:|---:|---|
| `m1_train` | Day 1–3 | `0..863` | 1,217,303 | 5,280,033 | Model 1 HPO(Day 1–2 학습, Day 3 검증) 및 최종 재학습(Day 1–3) |
| `m2_train` | Day 4 | `864..1151` | 421,562 | 1,820,910 | **Model 1 학습 미사용** (Model 2 학습용 예측 생성 구간) |
| `val` | Day 5 | `1152..1439` | 440,787 | 1,773,848 | v1 검증·정책 평가 및 Phase A-X 평가에 이미 사용됨 |
| `test` | Day 6 | `1440..1727` | 408,298 | 1,763,030 | v1 최종 테스트에 이미 사용됨 |

- **결측값 vs 실제 0 구분**: `real = valid AND NOT filled` (`coverage >= 0.8`). 정답 6시점은 반드시 `real == True`, 입력 24시점은 동일 `(task_index, segment_id)` 내 `valid OR filled` 허용. 실제 `0.0` 사용량과 결측 행이 분리 보존됨.
- **입력 길이(`h=6, 12, 24, 48`) 공통 코호트 정합성 실측**:
  - Alibaba Day 5 `h=48` 공통 창: **437,431개** (`h=24` 440,787개의 **99.24%**이며 엄밀한 부분집합 `origins_48 ⊂ origins_24` 확인).
  - Borg Day 5 `h=48` 공통 창: **1,722,507개** (`h=24` 1,773,848개의 **97.11%**이며 엄밀한 부분집합 `origins_48 ⊂ origins_24` 확인).
- **서버별 적격성 및 표본 분포 (Day 1–3 `h=24` 기준)**:
  - **Alibaba**: **100 / 100대** 모두 학습 적격 및 Day 5 평가 적격 (서버당 학습 창 min **3,286** / p10 4,931 / **median 12,179** / mean 12,173 / p90 18,679 / max **22,094**; Day 5 min 1,951 / max 7,635).
  - **Borg**: **100 / 100대** 모두 학습 적격 및 Day 5 평가 적격 (서버당 학습 창 min **20,776** / p10 27,974 / **median 50,633** / mean 52,800 / p90 79,407 / max **103,556**; Day 5 min 6,100 / max 37,621).
  - 모든 200개 서버가 최소 3,286개 학습 창을 보유하므로 Local OLS MLR(49개 파라미터)이 전 서버에서 과결정(overdetermined) 상태를 만족함.

### 3.2 Disk I/O 컬럼 감사 결과
- `preprocessed-v1.6`의 8개 Parquet 파일 전체 스키마를 DuckDB로 직접 조회한 결과, `alibaba_task_window.parquet` 및 `borg_task_window.parquet` 모두 아래 13개 컬럼만 포함:
  `dataset, server_id, task_id, window, cpu_mean, cpu_max, mem_mean, mem_max, coverage, valid, filled, segment_id, split`
- **양 데이터셋 모두 Disk I/O 관련 컬럼이 전혀 존재하지 않음.** 지침에 따라 임의의 신규 전처리 데이터셋을 생성하지 않고 `CPU mean + MEM mean + Disk I/O` 조건을 공식 제외하며 그 사유를 기록함.

---

## 4. 최종 5개 모델별 재사용 자산 및 공백 감사

- **MLR (Ordinary Least Squares)**: 기존 코드베이스(`model_registry.py` 등)에 **구현 및 실험 이력 없음** → 신규 구현 필수.
- **확정 신경망 3종 (`lstm`, `patchtst`, `itransformer`)**: `study_results/plus/checkpoint_manifest.json`(`SHA-256: e0ededa1...`)의 **18개 체크포인트(3모델 × 2데이터셋 × 3 seeds) 모두 `origin=A+3`로 검증 완료** (디스크 `forecast.pt` 18/18 SHA-256 일치, 재학습 불필요).

| 데이터셋 | 모델 | 확정 후보 | 하이퍼파라미터 | 고정 Epoch | 파라미터 수 | A+3 평균 학습 시간 | Day 5 A-X 예측 재사용 |
|---|---|---|---|---:|---:|---:|---|
| Alibaba | `lstm` | `c03` | `hidden=32, layers=1, dropout=0, batch=256, rmsprop, lr=0.001` | 8 | 5,004 | 79.0s | 3 seeds (`predictions.npy` 3건) |
| Alibaba | `patchtst` | `c11` | `patch=6, stride=3, hidden=32, heads=4, layers=2, ffn=64, drop=0.2, b=512, lr=0.001` | 9 | 19,110 | 148.3s | 3 seeds (`predictions.npy` 3건) |
| Alibaba | `itransformer` | `c10` | `hidden=32, heads=2, layers=2, ffn=128, drop=0.2, b=1024, lr=0.001` | 17 | 26,406 | 138.3s | 3 seeds (`predictions.npy` 3건) |
| Borg | `lstm` | `c01` | `hidden=128, layers=2, dropout=0.1, batch=256, adam, lr=0.0005` | 16 | 201,228 | 913.5s | 3 seeds (`predictions.npy` 3건) |
| Borg | `patchtst` | `c10` | `patch=6, stride=3, hidden=32, heads=4, layers=2, ffn=64, drop=0.2, b=512, lr=0.0005` | 10 | 19,110 | 690.3s | 3 seeds (`predictions.npy` 3건) |
| Borg | `itransformer` | `c03` | `hidden=64, heads=4, layers=3, ffn=64, drop=0.1, b=1024, lr=0.0005` | 13 | 77,638 | 612.0s | 3 seeds (`predictions.npy` 3건) |
| 양 도메인 | `persistence` | — | Parameter-free (`t` 값 6회 반복) | — | 0 | 0.0s | 2건 (`predictions.npy` 2건) |
| 양 도메인 | `mlr` | — | **신규 OLS (절편 포함, `rcond=1e-12`)** | Closed-form | 588 (`h=24, 2→2`) | 신규 측정 | 신규 생성 (2건) |

*(참고: PatchTST의 `patch=6, stride=3`은 `1 <= stride <= patch <= h` 조건을 `h ∈ {6, 12, 24, 48}` 모두에서 네이티브로 충족한다.)*

---

## 5. RQ별 완료 현황 vs 미완료(추가 필요) 구분

| RQ | 질문 요약 | 기존 완료·재사용 자산 | Phase B-M1 추가 필요 실험 |
|---|---|---|---|
| **RQ1** | 단변량 vs 다변량 | `M-Joint` 20건(A-X) + B0 MLR 2건 | `U-CPU`, `U-MEM`, `M-CPU`, `M-MEM` (**B2**, 구조적 동치 제외 64건) |
| **RQ2** *(최우선)* | Local vs Global | Global arm 20건(A-X) + B0 MLR 2건 | 100×2 전체 서버 Local(MLR 2건 + 신경망 90건) + 표본 수 통제 Global(18건) (**B1**, 110건) |
| **RQ3** | Cross-domain & Pooled | In-domain 20건(A-X) + B0 MLR 2건 | Cross-domain 20건 + Pooled 3종(`full`, `balanced`, `matched_alibaba`) 30건 (**B3**, 50건) |
| **RQ4** | 5개 모델 성능·비용 | Persistence + 신경망 3종(A+3/A-X) | Global OLS MLR 2건 (**B0**, 2건) + 5모델 동일 코호트 통합 비교 |
| **RQ5** | 입력 길이·변수 Ablation | `h=24` 및 기본 변수 20건(A-X) | `h ∈ {6, 12, 48}` 60건 + 보조 변수 3종(`+cpu_max`, `+mem_max`, `+both`) 42건 (**B4**, 102건; Disk I/O 부재 제외) |
| **RQ6** | 구조·정규화 기여 | **Phase A-X 완료 (전량 재사용)** | **0건** (H1–H5, 정규화·구조 ablation 전수 보존 및 재사용) |
| **RQ7** | 워크로드 특성별 성능 | **Phase A-X 완료 (전량 재사용)** | **0건 신규 학습** (B5 분석 노드에서 기존 `features.npz`로 MLR 구간 성능만 추가 산출) |
| **Model 2 연계** | 30분 최대 사용량·인터페이스 | Day 5 원시 예측 20건(A-X) | Day 4(`m2_train`) 5모델 예측 내보내기 22건 + Day 5 30분 피크 분석 2건 (**B5**, 24건) |
