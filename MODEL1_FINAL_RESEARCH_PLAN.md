# Model 1 최종 후속 연구 및 실험 계획 (Phase B-M1)

**브랜치**: `phase-b-m1`  
**ClearML 프로젝트**: `6D-PVEOverload/Phase-B-M1` (`lab-poc` Queue)  
**데이터셋**: `preprocessed-v1.6` (`dc52fbf80e964b7da2097d73d233b757`, `data_pipeline.py` 미변경 → 18대 Worker 로컬 캐시 즉시 재사용)  
**최종 모델 5종**: `persistence`, `mlr` (OLS), `lstm`, `patchtst`, `itransformer`  
**제외 범위**: Model 2 구현, Oracle/Router/Allocation/Quantile Regression/Phase C, 제외된 7개 기존 후보 모델의 신규 비교

---

## 1. OLS Multiple Linear Regression (MLR) 설계 (Phase B0)

- **모형 정의 (`model_registry.OLSLinear`, `mlr_model.py`)**:
  - 과거 입력 시계열 $X \in \mathbb{R}^{N \times H \times C_{\text{in}}}$을 $\mathbb{R}^{N \times (H \cdot C_{\text{in}})}$으로 평탄화하고 절편 열 $\mathbf{1}$을 추가하여, 미래 6시점 출력 $\mathbb{R}^{N \times (6 \cdot C_{\text{out}})}$을 직접 예측하는 순수 **Ordinary Least Squares** (Ridge/Lasso 미도입, NLinear/DLinear 재명명 금지).
  - 학습 데이터(Day 1–3, 실제 관측 행)만으로 산출한 `(mean, scale)`로 표준화한 뒤, 65,536행 청크 단위 **스트리밍 `float64` 정규방정식**($G = Z^T Z$, $B = Z^T Y_z$)을 누적하여 Borg 528만 창에서도 피크 메모리 < 30 MB로 정확한 최소 노름 OLS 해(대칭 고유값 분해, `rcond=1e-12`, `np.linalg.lstsq`와 수치 동치)를 산출.
  - 기존 `PhysicalForecast` 및 `phase-a-forecast-v2`(`weights_only=True`) 체크포인트 규약으로 직렬화하여 Local/Global/Pooled/Cross-domain 및 Model 2 인터페이스에서 신경망과 완전히 동일한 물리 단위 추론 경로를 사용.
  - 결정론적 모델이므로 의미 없는 3-seed 반복을 수행하지 않음(`seed=None`).

---

## 2. 단계별 실험 설계 및 중복 제거 원칙

### Phase B0 — 최종 5개 모델 기본 비교 (RQ4, Day 5 `h=24` 표준 코호트)
- **신규 작업 (2 CPU)**: Alibaba·Borg Global OLS MLR 학습, `forecast.pt` 저장, Day 5 `predictions.npy` 생성.
- **재사용**: `persistence` 2건 + 신경망 3종 × 3 seeds 18건 = 기존 A+3 체크포인트 18개 및 A-X Day 5 `predictions.npy` 20개 전량 재사용.

### Phase B1 — Local vs Global (RQ2, 최우선 연구질문, Day 5 `h=24`)
- **학습 단위**: 개별 워크로드(Task) 창 `(server_id, task_id)` (서버 집계 시계열 아님).
- **대상 서버**: Day 1–3 학습 구간만으로 판정한 **전체 200대 적격 서버** (Alibaba 100대 + Borg 100대).
- **비교 조건**:
  1. **Local (`bm1_local_mlr` 2 CPU + `bm1_local_neural` 90 GPU)**: 서버별 학습 워크로드·정규화 통계만 사용. 신경망 1,800개 Local 모델(3모델 × 2도메인 × 3 seeds × 100서버)을 **20서버/작업 배치**(90 GPU 작업)로 실행하며, **서버 1대 완료마다 `resume.pt`에 체크포인트 저장**해 장애 시 완료 서버를 재학습하지 않고 복구.
  2. **Global Full (재사용, 신규 0건)**: 기존 A-X/B0 Day 5 `predictions.npy`를 동일 서버별 평가 시점으로 슬라이싱.
  3. **표본 수 통제 Global (`global_matched_median`, 18 GPU + MLR 내장)**: 전체 100대 서버에서 **서버당 학습 창 중앙값**(`Alibaba 12,179`, `Borg 50,633`)만큼 균등 표집해 학습한 Global 모델로, 데이터 규모 효과와 다중 서버 다양성 효과를 분리. (MLR은 100대 각각의 정확한 `N_s` 표본 수 통제 `global_matched_exact`까지 CPU 2건 내에 함께 수행.)
  4. **Persistence**: 무학습 기준선이므로 Local/Global 중복 생성 제외.
- **평가 지표**: 서버별 MAE/RMSE, Global 우세 서버 비율, 학습 규모–성능 개선량 Spearman 상관, 총 모델 수·학습 시간·저장 용량(`checkpoint_bytes`)·추론 시간, 서버별 개선량 분포, 서버 단위 paired bootstrap(4,999회).

### Phase B2 — Univariate vs Multivariate (RQ1, Day 5 `h=24`)
- **5개 조건**: `U-CPU` (`cpu→cpu`), `U-MEM` (`mem→mem`), `M-CPU` (`cpu,mem→cpu`), `M-MEM` (`cpu,mem→mem`), `M-Joint` (`cpu,mem→cpu,mem`).
- **구조적 동치 및 중복 제거 (신규 64건 = 60 GPU + 4 CPU)**:
  - `M-Joint`: 전 5모델 기존 B0/A-X 재사용 (0건).
  - `persistence`: 전 조건 동일 (0건).
  - **`mlr`**: OLS 목적함수가 출력 열별로 완전 분리되므로 `M-CPU ≡ M-Joint[cpu]`, `M-MEM ≡ M-Joint[mem]` → `U-CPU`, `U-MEM`만 실행 (4 CPU).
  - **`patchtst`**: 채널 독립 구조(`x[:, :, self.cols]`)로 타깃 채널 외 입력을 읽지 않으므로 `M-CPU ≡ U-CPU`, `M-MEM ≡ U-MEM` → `U-CPU`, `U-MEM`만 실행(12 GPU; `M-Joint`는 공유 가중치를 CPU+MEM 공동 손실로 학습하므로 `U-CPU`/`U-MEM`과 구분됨).
  - **`lstm`, `itransformer`**: 4개 비중복 조건 모두 실행 (각 24 GPU).

### Phase B3 — Cross-domain 및 Pooled Learning (RQ3, Day 5 `h=24`)
- **In-domain (`Alibaba→Alibaba`, `Borg→Borg`)**: B0/A-X 재사용 (0건).
- **Cross-domain (`Alibaba→Borg`, `Borg→Alibaba`, 20건 = 18 GPU + 2 CPU)**: 원본 도메인 체크포인트와 원본 정규화 통계만 그대로 사용(대상 도메인 통계 재계산·추가 학습 금지).
- **Pooled Learning (각 1회 학습 후 Alibaba·Borg 양 도메인 Day 5 동시 평가, 30건 = 27 GPU + 3 CPU)**:
  1. `pooled_full`: 전체 Alibaba(1.22M) + 전체 Borg(5.28M) = **6.50M** 창 (Borg A+3 설정) — 데이터 손실 없는 최대 규모 통합.
  2. `pooled_balanced`: Alibaba 전체(1.22M) + Borg 균등 표집(1.22M) = **2.43M** 창 (Alibaba A+3 설정) — 오버샘플링 없는 50:50 도메인 균형 통합.
  3. `pooled_matched_alibaba`: Alibaba 608.6k + Borg 608.6k = **1.22M** 창 (Alibaba A+3 설정) — Alibaba 단일 도메인 대비 **총 표본 수 및 설정 완전 통제**.

### Phase B4 — 입력 길이 및 변수 Ablation (RQ5, 독립 단축 통제 — Cartesian Product 금지)
- **B4-a. 입력 길이 (`h ∈ {6, 12, 24, 48}`, 예측 6 steps 고정, 신규 60건 = 54 GPU + 6 CPU)**:
  - 모든 조건을 **`h=48` 공통 Day 5 평가 시작 시점 코호트**(Alibaba 437,431창, Borg 1,722,507창)에서 평가.
  - `h=24` 기준점은 기존 `h=24` `predictions.npy`를 검증된 `origins_48 ⊂ origins_24` 인덱스로 슬라이싱(재추론 0건). `persistence`는 길이 불변으로 제외.
- **B4-b. 입력 변수 (`h=24`, Day 5 표준 코호트, 신규 42건 = 36 GPU + 6 CPU)**:
  - 기본 `[cpu_mean, mem_mean]`(재사용) 대비 `+cpu_max`, `+mem_max`, `+cpu_max+mem_max` 3조건을 `mlr`, `lstm`, `itransformer`에서 비교.
  - `patchtst`(채널 독립) 및 `persistence`는 구조적 불변으로 제외, **Disk I/O는 `preprocessed-v1.6` 양 데이터셋 부재로 제외**.

### Phase B5 — Model 2 연계 분석 및 표준 인터페이스 (신규 24건 = 18 GPU + 6 CPU)
- **Day 5 30분 최대 사용량 예측 분석 (`bm1_peak_analysis`, 2 CPU)**:
  - 기존 A-X 20개 + B0 MLR 2개 Day 5 `predictions.npy` 재사용.
  - 미래 30분 최대 사용량 정의: **관측된 미래 6개 5분 평균 사용량의 최댓값** (실제 순간 피크나 실제 서비스 요구 자원량과 동일하지 않음을 명시).
  - 산출 지표: Horizon 1–6 MAE/RMSE, Peak MAE/RMSE, 과소예측률, 과소/과대예측 규모(전체·조건부), 과소예측 오차 분위수(p50/p75/p90/p95/p99), 서버 bootstrap 충분통계량 + A-X `features.npz` 기반 MLR 워크로드 구간 성능(RQ7 보완).
- **Model 2 학습용 예측 내보내기 (`bm1_m2_export`, 22건 = 18 GPU + 4 CPU)**:
  - Model 1 학습에 **전혀 사용되지 않은 Day 4 (`m2_train`)**에서 최종 5개 모델 전체 예측(`predictions.npy` + `m2_meta.json`) 생성. (`m2_interface.py`는 `m1_train` 내보내기를 코드 수준에서 차단하며 11개 필수 필드를 일관된 `M2ForecastBundle` 인터페이스로 제공.)

### Phase B6 — 통계 분석 및 RQ6/RQ7 재사용 (로컬 결정론적 발행, 0 ClearML 작업)
- **RQ6 · RQ7**: 검증 완료된 A-X 산출물(`reused_ax/`) 전량 재사용 + `mlr_workload_strata.csv` 통합.
- **공통 통계 규약**: 3-seed 평균±표본 표준편차(ddof=1), 서버 단위 paired bootstrap 4,999회, 95% percentile CI, 연구질문 family별 Holm 보정, `min_servers=8` / `min_windows=100` 미만 구간 판단 보류.

---

## 3. 필수 실험 vs 선택 실험 분리 및 예상 소요 시간

### 필수 실험 (기본 승인 대상 — 총 354건: GPU 322 · CPU 32)
| 단계 | 연구질문 | GPU | CPU | 합계 | 예상 Worker-시간 |
|---|---|---:|---:|---:|---:|
| Preflight Smoke | 파이프라인 검증 | 1 | 1 | **2** | 0.14 h |
| B0 | RQ4 (OLS MLR) | 0 | 2 | **2** | 0.17 h |
| B1 | RQ2 (Local 200서버 + Matched-Median Global) | 108 | 2 | **110** | 12.07 h |
| B2 | RQ1 (Univariate vs Multivariate) | 60 | 4 | **64** | 11.06 h |
| B3 | RQ3 (Cross-domain + Pooled 3종) | 45 | 5 | **50** | 6.83 h |
| B4 | RQ5 (History 3종 + Features 3종) | 90 | 12 | **102** | 18.13 h |
| B5 | Model 2 Day 4 Export + Day 5 Peak/MLR Strata | 18 | 6 | **24** | 2.52 h |
| **합계** | **RQ1–RQ7 + Model 2 연계 전체** | **322** | **32** | **354** | **50.93 h** |

- **중복 제거 절감량**: 총 **268건** 제거 (A+3 체크포인트 18 + A-X Day 5 예측 20 + 결정론적 seed 4 + Persistence 불변 10 + Global-on-local 18 + B2 `M-Joint`/OLS/PatchTST 36 + B3 in-domain/통합평가 80 + B4 `h=24` 슬라이싱/PatchTST/Disk I/O 60 + B5 Day 5 재사용 22).
- **예상 소요 시간 (A+3·A-X 실측 Task당 벽시계 시간 기준, tail 및 로컬 발행 포함)**:
  - **18대 전량 가동**: 약 **3.0 ~ 3.9시간** (기대 **3.4시간**)
  - **13대 가동 (팀원 Model 2 5대와 클러스터 공유 시)**: 약 **4.1 ~ 5.3시간** (기대 **4.6시간**)
  - **8대 가동 (최소 권장)**: 약 **6.5 ~ 8.5시간** (기대 **7.4시간**)

### 선택 실험 (기본 비활성화 — 필요 시 플래그로 별도 승인 가능)
| 플래그 | 내용 | 추가 작업 수 | 추가 Worker-시간 |
|---|---|---:|---:|
| `--opt-b1-exact-matched-neural` | 신경망 3종 200대 서버별 정확한 `N_s` 표본 수 통제 Global | +90 GPU | ~11.0 h |
| `--opt-b3-pooled-matched-borg` | Borg 단일 도메인 동일 표본 수(5.28M, 1.22M Ali + 4.06M Borg) Pooled | +9 GPU, +1 CPU | ~2.8 h |
| `--opt-b5-day6-export` | Day 6 (`test`, 기존 v1 평가 이력 명시) Model 2 예측 내보내기 | +18 GPU, +4 CPU | ~2.1 h |

---

## 4. 방법론적 한계 및 타당성 보호

1. **기존 평가 구간 재사용 한계**: `preprocessed-v1.6`에는 Day 7+가 없으며 Day 5는 v1 검증·A-X에, Day 6은 v1 테스트에 이미 사용되었으므로 Phase B-M1 Day 5 결과는 독립 미사용 테스트가 아닌 **확정 모델에 대한 사후/후속 통제 비교**로 해석한다.
2. **하이퍼파라미터 고정**: B1–B4는 Day 3에서 확정된 A+ 하이퍼파라미터와 고정 epoch를 유지하므로(Day 5 결과로 재튜닝 금지), 입력 길이·변수·표본 규모 변경 시 최적 수렴점과의 차이는 고정 예산 조건 하의 결과로 해석한다.
3. **30분 최대 사용량 정의 한계**: `max_{h=1..6} y_h`는 5분 평균값 6개의 최댓값이며 초 단위 순간 피크나 실제 SLA 요구 자원량과 동일하지 않다.
4. **Disk I/O 부재**: `preprocessed-v1.6` 두 데이터셋 모두에 Disk I/O가 부재하여 해당 변수 ablation은 수행하지 않는다.
5. **로컬-글로벌 표본 규모와 다양성**: 100대 서버별 학습 표본 크기 편차(Alibaba 3.3k–22.1k, Borg 20.8k–103.6k)로 인해, 전체 Global 대비 개선량은 `global_matched_median`(MLR은 `global_matched_exact` 포함)과 함께 해석하여 규모 효과와 다양성 효과를 분리한다.
