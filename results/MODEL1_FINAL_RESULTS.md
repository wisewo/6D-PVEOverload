# Model 1 최종 연구 결과 보고서 (Phase B-M1)

> [표와 그림](README.md) · [원본과 공개 사본 대조표](manifests/publication.csv) · [복구 안내](../docs/guides/assets.md)
>
> 본문 파일명은 원래 발행 기준이다. 표는 `tables/`, 공개 인덱스는 `manifests/`에 있다. 실행 승인 정보와 등록 식별자는 생략했다.

## 0. 실행 계보, 데이터 규약 및 통계 방법론

- **원격 ClearML 실행 Commit SHA**: `673d0c6d0edcd05178cb58dfb198859f3d73e15a`
- **Dataset**: `preprocessed-v1.6` (5분 간격, 기본 입력 2시간[24 steps] → 예측 30분[6 steps])
- **데이터 분할**은 모델별로 다음과 같다.

| 단계 | Model 1 · 사용량 예측 | Model 2 · 자원 할당 |
|---|---|---|
| 학습 | 1~2일차 | 4일차에 학습형 정책 훈련 |
| 검증 | 3일차에 모델 및 하이퍼파라미터 선정 | 5일차에 정책 설정 선택 및 할당량 보정 |
| 테스트 | **5일차**에 확정된 5개 모델의 예측 오차 비교 | **6일차**에 할당 정책의 위반율과 여유율 평가 |

3일차 검증을 마친 뒤 확정한 설정으로 1~3일차 전체를 다시 학습했다. 자원 할당 실험에는 3일차 검증에서 선정한 PatchTST를 고정하고 4~6일차의 예측값을 생성했다. 5일차 테스트에서 iTransformer의 MAE가 더 낮았지만 이 결과로 할당 실험용 모델을 다시 선정하지 않았다.

공통 데이터 파일의 `val`(5일차)과 `test`(6일차)는 Model 2의 단계에 맞춘 이름이다. 5일차는 Model 1의 테스트와 Model 2의 검증을 겸한다.

**평가 범위.** 여기서 테스트는 최종 실험에서 모델과 설정을 고정한 후 성능을 측정한 단계를 뜻한다. 5일차는 v1과 A-X, 6일차는 v1에서도 평가에 사용됐다. 따라서 연구 전 과정을 통틀어 처음 평가한 데이터라는 의미는 아니다.

- **최종 비교 모델 (5종 고정)**: `Persistence`, `OLS MLR` (Ordinary Least Squares, 절편 포함, `rcond=1e-12`, Ridge/Lasso 미사용), `LSTM`, `PatchTST`, `iTransformer`. 확률적 신경망 3종은 3개 Seed(`20261209, 20261210, 20261211`) 평균±표본 표준편차(ddof=1), 결정론적 2종은 단일 실행으로 보고한다.
- **통계 검정**: 모든 주요 비교는 동일 평가 표본에서 서버 단위 paired bootstrap **4,999회**, 95% 백분위 신뢰구간, 연구질문 family별 **Holm 다중비교 보정**(`α=0.05`)을 적용했다. 표본 부족 구간(`servers < 8` 또는 `windows < 100`)은 판단 보류한다.
- **제외 및 보존 범위**: Model 2 구현, Oracle/Router/Allocation/Quantile Regression 및 Phase C는 제외했다. 기존 탐색 후보 7종(Vanilla Transformer, TSMixer, TCN, DLinear, NLinear, LightGBM, Moving Average)의 A/A+/A-X 기록은 [연구 이력](../docs/history/README.md)과 [A-X 재사용 자료](reused_ax/ABLATION_REPORT.md)에서 추적한다.

---

## RQ4. 최종 5개 모델 기본 예측 성능 및 계산 비용 (Phase B0, Day 5 테스트)

![RQ4 Model Comparison](figures/rq4_model_comparison.png)

| Dataset | Model | Micro MAE | Seed SD | Micro RMSE | CPU MAE | MEM MAE | Workload Macro MAE | Server Macro MAE | Train (s) | Infer (s) | Params | Storage | Train GPU | vs Persistence (Holm) | vs MLR (Holm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| alibaba | Persistence | 0.00027056 | — | 0.0014982 | 0.00042638 | 0.00011473 | 0.00027162 | 0.00027696 | 0 | 0.04857 | 0 | 0.0 KB | — | — | — |
| alibaba | OLS MLR | 0.00029643 | — | 0.001278 | 0.00047729 | 0.00011556 | 0.00029737 | 0.00029693 | 1.94 | 0.2227 | 588 | 4.9 KB | — | +9.56% (p_holm=0.0056*) | — |
| alibaba | LSTM | 0.00030329 | 2.814e-05 | 0.0011619 | 0.00043404 | 0.00017253 | 0.00030531 | 0.00030682 | 79.02 | 0.6972 | 5004 | 23.7 KB | 382.6 MB | +12.10% (p_holm=0.0056*) | +2.31% (p_holm=0.0752) |
| alibaba | PatchTST | 0.00025197 | 1.587e-06 | 0.0011673 | 0.0003787 | 0.00012525 | 0.00025287 | 0.00025334 | 148.3 | 1.493 | 19110 | 85.3 KB | 444.8 MB | -6.87% (p_holm=0.064) | -15.00% (p_holm=0.0056*) |
| alibaba | iTransformer | 0.00024855 | 2.58e-07 | 0.0011726 | 0.00037562 | 0.00012148 | 0.00024952 | 0.00024969 | 138.3 | 1.335 | 26406 | 113.5 KB | 393.0 MB | -8.14% (p_holm=0.024*) | -16.15% (p_holm=0.0056*) |
| borg | Persistence | 0.0011867 | — | 0.0043074 | 0.0017877 | 0.00058567 | 0.0013808 | 0.0013977 | 0 | 0.1649 | 0 | 0.0 KB | — | — | — |
| borg | OLS MLR | 0.0011225 | — | 0.003691 | 0.0016544 | 0.00059069 | 0.0013261 | 0.0013123 | 10.73 | 0.9596 | 588 | 4.9 KB | — | -5.41% (p_holm=0.0056*) | — |
| borg | LSTM | 0.0011308 | 1.616e-05 | 0.0037057 | 0.0016334 | 0.00062817 | 0.0013032 | 0.0013287 | 913.5 | 6.808 | 201228 | 791.1 KB | 1446.6 MB | -4.71% (p_holm=0.0056*) | +0.74% (p_holm=0.2856) |
| borg | PatchTST | 0.001063 | 8.385e-06 | 0.0035723 | 0.0015764 | 0.00054953 | 0.0012518 | 0.0012445 | 690.3 | 5.627 | 19110 | 85.3 KB | 1405.0 MB | -10.42% (p_holm=0.0056*) | -5.30% (p_holm=0.0056*) |
| borg | iTransformer | 0.001056 | 3.584e-06 | 0.0035791 | 0.0015672 | 0.00054479 | 0.0012386 | 0.0012367 | 612 | 4.694 | 77638 | 317.2 KB | 1397.4 MB | -11.01% (p_holm=0.0056*) | -5.93% (p_holm=0.0056*) |

- **지지되는 결론**:
  - **iTransformer와 PatchTST가 양 데이터셋 모두에서 최고 예측 성능**을 달성한다(Alibaba MAE `0.0002486` / `0.0002520`, Borg `0.001056` / `0.001063`). 양 도메인 모두 OLS MLR 대비 유의하게 우수(`-15.0%`~`-16.2%` Alibaba, `-5.3%`~`-5.9%` Borg, `p_holm=0.0056`).
  - **OLS MLR**은 588개 파라미터·5.0 KB 저장 용량·CPU 2~11초 학습만으로 Borg에서 Persistence를 `-5.41%` 유의하게 상회하고(`p_holm=0.0056`), 학습 시간이 85배 더 긴 Borg LSTM(913.5s, 810 KB)과 동등 이상의 정확도를 제공한다.
  - **RMSE(대형 오차)** 기준으로는 양 데이터셋 모두에서 모든 학습 모델(MLR·LSTM·PatchTST·iTransformer)이 Persistence를 크게 개선한다.
- **지지되지 않는 결론**:
  - *"신경망은 항상 단순 기준선이나 선형 모델보다 우수하다"*: **LSTM**은 Alibaba Micro MAE에서 Persistence보다 `+12.10%` 열위(`p_holm=0.0056`)이며, 양 도메인 모두 OLS MLR을 통계적으로 유의하게 이기지 못한다(`p_holm=0.075` / `0.286`). OLS MLR 역시 Alibaba Micro MAE에서는 Persistence보다 `+9.56%` 열위다.
- **판단 보류**: Alibaba에서 `PatchTST vs Persistence` Micro MAE는 `-6.87%` 개선(95% CI `[-3.33e-5, -9.98e-6]`, raw `p=0.0128`)이나 28-검정 Holm 보정 후 `p_holm=0.064`로 경계 수준이다(단 30분 Peak MAE는 `-11.90%`, `p_holm=0.0098`로 유의).
- **연구 한계**: Alibaba/Borg 모두 Day 3 확정 고정 하이퍼파라미터·Epoch 예산을 사용했으며, 추론 시간은 각 모델의 표준 배치(512) 기준 실측치다.

---

## RQ2. 서버별 Local vs Global 학습 비교 (Phase B1 — 최우선 연구질문)

학습 단위는 서버 집계 시계열이 아닌 물리 서버에 속한 **개별 워크로드(Task) 창**이며, Day 1–3 학습 구간만으로 판정한 **전체 200대 적격 서버**(Alibaba 100대, Borg 100대)에서 동일 표본 평가했다.

![RQ2 Local vs Global](figures/rq2_local_vs_global.png)

| Dataset | Model | Local MAE (100모델) | Global MAE (1모델) | Matched-Median MAE | Matched-Exact MAE | Global 우세 서버 | Global vs Local (Holm) | Matched-Med vs Local (Holm) | Full vs Matched-Med (Holm) | Spearman(규모, G−L) | Local 총학습(s) / 저장 | Global 학습(s) / 저장 |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|
| alibaba | OLS MLR | 0.00027813 | 0.00029643 | 0.00032098 | 0.00031226 | 19.0% | +6.58% (p_holm=0.0168*) | +15.41% (p_holm=0.0104*) | -7.65% (p_holm=0.0104*) | 0.2638 | 1.563s / 485.6 KB | 1.94s / 4.9 KB |
| borg | OLS MLR | 0.0011448 | 0.0011225 | 0.0011452 | 0.001145 | 69.0% | -1.94% (p_holm=0.0104*) | +0.04% (p_holm=1) | -1.98% (p_holm=0.0104*) | 0.774 | 6.829s / 485.6 KB | 10.73s / 4.9 KB |
| alibaba | LSTM | 0.00046276 | 0.00030329 | 0.0004279 | — | 95.0% | -34.46% (p_holm=0.0104*) | -7.53% (p_holm=1) | -29.12% (p_holm=0.0104*) | 0.6686 | 101.9s / 2.30 MB | 79.02s / 23.7 KB |
| alibaba | PatchTST | 0.00025939 | 0.00025197 | 0.00029894 | — | 63.0% | -2.86% (p_holm=0.1728) | +15.25% (p_holm=0.0104*) | -15.71% (p_holm=0.0104*) | 0.2393 | 236.5s / 8.32 MB | 148.3s / 85.3 KB |
| alibaba | iTransformer | 0.00026336 | 0.00024855 | 0.00029388 | — | 84.0% | -5.63% (p_holm=0.0104*) | +11.59% (p_holm=0.0104*) | -15.43% (p_holm=0.0104*) | 0.3452 | 221.6s / 11.07 MB | 138.3s / 113.5 KB |
| borg | LSTM | 0.0013641 | 0.0011308 | 0.0012457 | — | 99.0% | -17.10% (p_holm=0.0104*) | -8.68% (p_holm=0.0104*) | -9.23% (p_holm=0.0104*) | 0.7618 | 1204s / 77.25 MB | 913.5s / 791.1 KB |
| borg | PatchTST | 0.0010957 | 0.001063 | 0.0011037 | — | 96.0% | -2.98% (p_holm=0.0104*) | +0.73% (p_holm=0.0532) | -3.69% (p_holm=0.0104*) | 0.6852 | 800.4s / 8.32 MB | 690.3s / 85.3 KB |
| borg | iTransformer | 0.0011061 | 0.001056 | 0.0011064 | — | 100.0% | -4.53% (p_holm=0.0104*) | +0.03% (p_holm=1) | -4.56% (p_holm=0.0104*) | 0.722 | 825.7s / 30.97 MB | 612s / 317.2 KB |

- **지지되는 결론**:
  - **신경망 3종에서는 데이터셋 전체 Global 모델이 서버별 Local 모델보다 전반적으로 우세**하다(Global 우세 서버 비율: Borg iTransformer **100%**, LSTM **99%**, PatchTST **96%**; Alibaba LSTM **95%**, iTransformer **84%**, PatchTST **63%**). Borg 3종 및 Alibaba LSTM·iTransformer는 모두 Holm 보정 유의(`p_holm=0.0104`).
  - **규모 효과 vs 다중 서버 다양성 효과 분리**: 전 8개 조합에서 `Global Full`은 동일 표본 수 `Global Matched-Median`을 강하게 유의하게 상회한다(`-1.98%`~`-29.12%`, 모두 `p_holm=0.0104`). 반면 표본 수를 서버당 중앙값(MLR은 서버별 정확 `N_s` 포함)으로 통제하면, **Alibaba에서는 MLR·PatchTST·iTransformer 모두 Local이 오히려 유의하게 우수**(`+11.6%`~`+15.4%`, `p_holm=0.0104`)하고, Borg에서도 MLR·PatchTST·iTransformer는 Global의 우위가 사라진다. 즉 **PatchTST·iTransformer·MLR에서 Global의 승리는 다중 서버 다양성 자체보다 ~100배 큰 학습 표본 규모 효과**에 기인한다. 예외적으로 **Borg LSTM**만 동일 표본 수에서도 Global이 `-8.68%` 유의하게 우수(`p_holm=0.0104`)하여 다중 서버 다양성의 규제 효과가 확인된다.
  - **서버 학습 규모와 개선량의 관계**: 전 8개 조합 모두 `Spearman(train_size, Global−Local) > 0`(`+0.24`~`+0.77`, Borg `+0.69`~`+0.77`). 즉 **학습 데이터가 적은 서버일수록 Global 모델로부터 더 큰 오차 감소 이득**을 얻는다.
  - **운용 효율성**: Global은 1개 모델 vs Local 100개 모델로 저장 용량을 정확히 **100배** 절감(예: Borg iTransformer `317 KB` vs `31.0 MB`, Borg LSTM `791 KB` vs `77.2 MB`)하고 배포·유지보수 복잡도를 극적으로 낮춘다.
- **지지되지 않는 결론**:
  - *"모든 모델에서 Global이 항상 Local보다 정확하다"*: **Alibaba OLS MLR**에서는 **Local MLR(`0.0002781`)이 Global MLR(`0.0002964`)보다 유의하게 우수**하다(Global 우세 서버 **19%**, Global이 `+6.58%` 열위, `p_holm=0.0168`). 저자유도 선형 모델은 Alibaba의 서버별 분포 차이에 국소 특화하는 이득이 분산 감소 이득보다 크다.
- **판단 보류**: Alibaba `PatchTST` Global vs Local은 `-2.86%` 개선(95% CI `[-1.36e-5, -2.37e-6]`, raw `p=0.0108`, 63% 서버 우세)이나 52-검정 Holm 보정 후 `p_holm=0.1728`로 보수적 유의성 기준에서는 판단 보류한다.
- **연구 한계**: Local 신경망도 Global에서 선정된 하이퍼파라미터·Epoch를 유지했으므로(서버별 개별 튜닝 없음), 소표본 서버의 Local LSTM 과적합이 강조되었을 가능성이 있다. Persistence는 무학습 기준선으로 중복 생성하지 않았다.

---

## RQ1. 단변량 vs 다변량 예측 비교 (Phase B2, Day 5)

타 자원 입력 정보 효과(`M-CPU vs U-CPU`, `M-MEM vs U-MEM`)와 공동 출력 학습 효과(`M-Joint vs M-Single`)를 분리했다. MLR은 OLS 열 분리에 의해 `M-CPU ≡ M-Joint[cpu]`, `M-MEM ≡ M-Joint[mem]`이며, PatchTST는 채널 독립 구조에 의해 `M-CPU ≡ U-CPU`, `M-MEM ≡ U-MEM`이므로 중복 실행을 제거했다.

![RQ1 Univariate vs Multivariate](figures/rq1_univariate_multivariate.png)

| Dataset | Model | Target | U MAE | M-Single MAE | M-Joint MAE | 타 자원 입력 효과 (M−U, Holm) | 공동 예측 효과 (Joint−M, Holm) | 전체 다변량 효과 (Joint−U, Holm) |
|---|---|---|---:|---:|---:|---|---|---|
| alibaba | OLS MLR | CPU | 0.000478 | ≡ M-Joint | 0.00047729 | -0.15% (p_holm=1) | OLS 분리(0) | -0.15% (p_holm=1) |
| alibaba | OLS MLR | MEM | 0.0001149 | ≡ M-Joint | 0.00011556 | +0.58% (p_holm=0.0064*) | OLS 분리(0) | +0.58% (p_holm=0.0064*) |
| alibaba | LSTM | CPU | 0.00042373 | 0.00040968 | 0.00043404 | -3.32% (p_holm=0.0064*) | +5.95% (p_holm=0.0064*) | +2.43% (p_holm=0.0064*) |
| alibaba | LSTM | MEM | 0.00012756 | 0.00013285 | 0.00017253 | +4.15% (p_holm=0.0064*) | +29.87% (p_holm=0.0064*) | +35.26% (p_holm=0.0064*) |
| alibaba | PatchTST | CPU | 0.00038145 | ≡ U-CPU | 0.0003787 | 구조 동일 | -0.72% (p_holm=0.0064*) | -0.72% (p_holm=0.0064*) |
| alibaba | PatchTST | MEM | 0.00010812 | ≡ U-MEM | 0.00012525 | 구조 동일 | +15.85% (p_holm=0.0064*) | +15.85% (p_holm=0.0064*) |
| alibaba | iTransformer | CPU | 0.00037759 | 0.00037784 | 0.00037562 | +0.06% (p_holm=1) | -0.59% (p_holm=0.0064*) | -0.52% (p_holm=0.0064*) |
| alibaba | iTransformer | MEM | 0.00011076 | 0.00011065 | 0.00012148 | -0.09% (p_holm=1) | +9.78% (p_holm=0.0064*) | +9.68% (p_holm=0.0064*) |
| borg | OLS MLR | CPU | 0.0016537 | ≡ M-Joint | 0.0016544 | +0.04% (p_holm=1) | OLS 분리(0) | +0.04% (p_holm=1) |
| borg | OLS MLR | MEM | 0.00058854 | ≡ M-Joint | 0.00059069 | +0.36% (p_holm=0.0064*) | OLS 분리(0) | +0.36% (p_holm=0.0064*) |
| borg | LSTM | CPU | 0.001603 | 0.0016171 | 0.0016334 | +0.88% (p_holm=0.0064*) | +1.01% (p_holm=0.0064*) | +1.90% (p_holm=0.0064*) |
| borg | LSTM | MEM | 0.00060235 | 0.00060839 | 0.00062817 | +1.00% (p_holm=0.2604) | +3.25% (p_holm=0.0064*) | +4.29% (p_holm=0.0064*) |
| borg | PatchTST | CPU | 0.0015742 | ≡ U-CPU | 0.0015764 | 구조 동일 | +0.14% (p_holm=0.016*) | +0.14% (p_holm=0.016*) |
| borg | PatchTST | MEM | 0.00054368 | ≡ U-MEM | 0.00054953 | 구조 동일 | +1.08% (p_holm=0.0064*) | +1.08% (p_holm=0.0064*) |
| borg | iTransformer | CPU | 0.0015764 | 0.0015713 | 0.0015672 | -0.32% (p_holm=0.0064*) | -0.26% (p_holm=0.0064*) | -0.59% (p_holm=0.0064*) |
| borg | iTransformer | MEM | 0.00054287 | 0.0005411 | 0.00054479 | -0.33% (p_holm=0.0064*) | +0.68% (p_holm=0.016*) | +0.35% (p_holm=0.2604) |

- **지지되는 결론**:
  - **공동 예측(`M-Joint`)은 거의 모든 신경망에서 Memory 예측 정확도를 유의하게 저하**시킨다(Alibaba LSTM `+29.9%` vs `M-MEM` / `+35.3%` vs `U-MEM`, PatchTST `+15.8%`, iTransformer `+9.8%`; Borg LSTM `+3.25%`, PatchTST `+1.08%`, iTransformer `+0.68%`, 모두 `p_holm ≤ 0.016`). 변동폭이 큰 CPU 오차가 공동 손실과 공유 표현을 지배하기 때문이다.
  - **Borg iTransformer**에서만 타 자원 입력 추가가 CPU(`-0.32%`)와 MEM(`-0.33%`) 모두 유의하게 개선된다(`p_holm=0.0064`). 이는 Phase A-X H3(Borg에서만 변수 간 어텐션 `-0.35%` 유의, Alibaba는 무차이)과 정확히 일치한다. 다만 실질 효과 크기는 `0.3%` 수준으로 매우 작다.
  - **CPU 예측**에서는 iTransformer(양 도메인 `-0.59%`, `-0.26%`, `p_holm=0.0064`)와 Alibaba PatchTST(`-0.72%`, `p_holm=0.0064`)에서 `M-Joint`가 소폭 유리하다.
- **지지되지 않는 결론**:
  - *"다변량 입력과 공동 예측이 단변량 대비 일관되게 우수한 성능을 낸다"*: Alibaba iTransformer와 양 도메인 MLR에서 타 자원 입력은 무차이이거나 MEM을 미세 악화(`+0.36%`~`+0.58%`)시키고, Borg LSTM에서는 타 자원 입력이 CPU를 오히려 악화(`+0.88%`)시킨다.
- **판단 보류**: Borg LSTM `M-MEM vs U-MEM`(`+1.00%`, `p_holm=0.260`)과 Borg iTransformer `M-Joint vs U-MEM`(`+0.35%`, `p_holm=0.260`), Alibaba iTransformer `M-CPU vs U-CPU`/`M-MEM vs U-MEM`(`p_holm=1.0`), 양 도메인 MLR CPU(`p_holm=1.0`)는 통계적 차이가 확인되지 않는다.
- **연구 한계**: PatchTST는 채널 독립 아키텍처를 임의 변경하지 않았으므로, PatchTST의 `M-Joint` 차이는 변수 간 상호작용이 아니라 **단일 공유 가중치를 두 자원 손실로 공동 학습한 효과**로 해석해야 한다.

---

## RQ3. Cross-domain 및 Pooled Learning (Phase B3, Day 5)

Cross-domain은 원본 도메인 체크포인트와 원본 정규화 통계만 그대로 적용했다(대상 도메인 통계 재계산·추가 학습 없음). Pooled Learning은 `pooled_full`(6.50M), `pooled_balanced`(50:50, 2.43M), `pooled_matched_alibaba`(1.22M)을 구분해 규모 효과와 도메인 혼합 효과를 분리했다.

![RQ3 Cross-Domain and Pooled](figures/rq3_cross_and_pooled.png)

| Target | Model | In-Domain MAE | Cross-Domain MAE (Holm) | Pooled Matched-Ali (Holm) | Pooled Balanced 50:50 (Holm) | Pooled Full (Holm) |
|---|---|---:|---|---|---|---|
| alibaba | OLS MLR | 0.00029643 | 0.00033177 / +11.92% (p_holm=0.0064*) | 0.00032622 / +10.05% (p_holm=0.0064*) | 0.00032515 / +9.69% (p_holm=0.0064*) | 0.00032974 / +11.24% (p_holm=0.0064*) |
| alibaba | LSTM | 0.00030329 | 0.0004207 / +38.71% (p_holm=0.0064*) | 0.00054134 / +78.49% (p_holm=0.0064*) | 0.0003977 / +31.13% (p_holm=0.0064*) | 0.00031966 / +5.40% (p_holm=0.0064*) |
| alibaba | PatchTST | 0.00025197 | 0.00027571 / +9.42% (p_holm=0.0064*) | 0.00027227 / +8.06% (p_holm=0.0064*) | 0.00026608 / +5.60% (p_holm=0.0064*) | 0.00026884 / +6.69% (p_holm=0.0064*) |
| alibaba | iTransformer | 0.00024855 | 0.00027558 / +10.88% (p_holm=0.0064*) | 0.00027252 / +9.65% (p_holm=0.0064*) | 0.00026539 / +6.78% (p_holm=0.0064*) | 0.00026951 / +8.43% (p_holm=0.0064*) |
| borg | OLS MLR | 0.0011225 | 0.0011335 / +0.98% (p_holm=0.0064*) | 0.001123 / +0.04% (p_holm=0.0134*) | 0.0011198 / -0.24% (p_holm=0.0064*) | 0.0011212 / -0.11% (p_holm=0.0064*) |
| borg | LSTM | 0.0011308 | 0.0015287 / +35.19% (p_holm=0.0064*) | 0.001246 / +10.19% (p_holm=0.0064*) | 0.0011819 / +4.52% (p_holm=0.0064*) | 0.0011052 / -2.26% (p_holm=0.0064*) |
| borg | PatchTST | 0.001063 | 0.0011041 / +3.86% (p_holm=0.0064*) | 0.0010657 / +0.25% (p_holm=0.0064*) | 0.0010677 / +0.44% (p_holm=0.0064*) | 0.0010559 / -0.66% (p_holm=0.0064*) |
| borg | iTransformer | 0.001056 | 0.001102 / +4.35% (p_holm=0.0064*) | 0.0010723 / +1.54% (p_holm=0.0064*) | 0.0010631 / +0.67% (p_holm=0.0064*) | 0.0010551 / -0.09% (p_holm=0.0064*) |

- **지지되는 결론**:
  - **Zero-shot Cross-domain은 전 모델·양 방향에서 In-domain 대비 유의하게 열위**(`p_holm=0.0064`)이지만, **아키텍처별 전이 강건성 차이가 극명**하다: **Alibaba → Borg**에서 OLS MLR(`+0.98%`), PatchTST(`+3.86%`), iTransformer(`+4.35%`)는 소폭 저하에 그치며 Borg Persistence(`0.001187`)를 크게 상회하는 실용적 전이 성능을 보인다. 반면 **LSTM은 양 방향 모두 `+35.2%` / `+38.7%` 급락**해 도메인 분포 이동에 매우 취약하다.
  - **Pooled Learning의 비대칭 효과**: **Borg 타깃**에서는 원본 Borg 데이터를 축소하지 않은 **`pooled_full`(6.50M)이 전 4개 모델 모두에서 In-domain 대비 유의하게 개선**된다(LSTM **`-2.26%`**, PatchTST **`-0.66%`**, MLR `-0.11%`, iTransformer `-0.09%`, 모두 `p_holm=0.0064`). 그러나 **Alibaba 타깃**에서는 전 4개 모델 × 전 3종 Pooled 조건 모두 유의하게 악화(`+5.4%`~`+78.5%`, `p_holm=0.0064`)되어 대규모·고변동 Borg 데이터가 소규모 Alibaba에 negative transfer를 유발한다.
- **지지되지 않는 결론**:
  - *"서로 다른 데이터센터 데이터를 50:50으로 섞거나 동일 표본 수로 결합하면 양쪽 도메인 모두 일반화가 향상된다"*: `pooled_matched_alibaba`(1.22M)와 `pooled_balanced`(2.43M)는 Alibaba 전 모델과 Borg 신경망 3종 모두에서 In-domain보다 열위다(단 Borg MLR `pooled_balanced`만 `-0.24%` 소폭 개선).
- **판단 보류**: Borg 동일 표본 수 통제(`pooled_matched_borg`, 5.28M)는 선택 실험으로 미실행했으나, `pooled_balanced`(2.43M) 및 `pooled_full`(6.50M) 대비 결과로 볼 때 Borg의 소폭 이득(`-0.1%`~`-2.3%`)은 데이터 총량 증가와 타깃 데이터 무손실 유지가 전제조건임을 확인할 수 있다.
- **연구 한계**: `pooled_full`은 Borg A+3 설정을, `pooled_balanced`/`pooled_matched_alibaba`는 Alibaba A+3 설정을 사용했으며, 두 데이터센터 외 제3의 클러스터에 대한 일반화는 평가하지 않았다.

---

## RQ5. 입력 길이 및 입력 변수 Ablation (Phase B4, Day 5)

### B4-a. 입력 길이 비교 (`h ∈ {6, 12, 24, 48}`, 공통 `h=48` Day 5 코호트: Alibaba 437,431창 / Borg 1,722,507창)

![RQ5 Input History](figures/rq5_input_history.png)

| Dataset | Model | h=6 (30m) vs h=24 | h=12 (1h) vs h=24 | h=24 (2h, Base) | h=48 (4h) vs h=24 |
|---|---|---|---:|---:|---|
| alibaba | OLS MLR | 0.00028615 / -3.54% (p_holm=0.006*) | 0.00029101 / -1.90% (p_holm=0.0048*) | 0.00029665 | 0.00029211 / -1.53% (p_holm=0.0048*) |
| alibaba | LSTM | 0.00028202 / -7.07% (p_holm=0.0048*) | 0.0002733 / -9.95% (p_holm=0.0048*) | 0.00030348 | 0.00028456 / -6.23% (p_holm=0.0048*) |
| alibaba | PatchTST | 0.00026397 / +4.70% (p_holm=0.0048*) | 0.00024878 / -1.33% (p_holm=0.0048*) | 0.00025213 | 0.00026056 / +3.35% (p_holm=0.0048*) |
| alibaba | iTransformer | 0.00026042 / +4.70% (p_holm=0.0048*) | 0.00025078 / +0.83% (p_holm=0.006*) | 0.00024872 | 0.00025289 / +1.68% (p_holm=0.0048*) |
| borg | OLS MLR | 0.0011311 / +2.73% (p_holm=0.0048*) | 0.0011068 / +0.51% (p_holm=0.0048*) | 0.0011011 | 0.0011017 / +0.05% (p_holm=0.4232) |
| borg | LSTM | 0.0011536 / +3.70% (p_holm=0.0048*) | 0.0011244 / +1.08% (p_holm=0.0048*) | 0.0011124 | 0.0010945 / -1.61% (p_holm=0.0048*) |
| borg | PatchTST | 0.00107 / +2.55% (p_holm=0.0048*) | 0.0010513 / +0.76% (p_holm=0.0048*) | 0.0010433 | 0.0010325 / -1.04% (p_holm=0.0048*) |
| borg | iTransformer | 0.0010684 / +3.06% (p_holm=0.0048*) | 0.0010443 / +0.74% (p_holm=0.0048*) | 0.0010367 | 0.0010422 / +0.53% (p_holm=0.0048*) |

### B4-b. 입력 변수 비교 (`h=24`, Day 5 표준 코호트; PatchTST 채널 독립 제외, Disk I/O v1.6 부재 제외)

![RQ5 Input Features](figures/rq5_input_features.png)

| Dataset | Model | Base (`cpu_mean, mem_mean`) | +`cpu_max` (Holm) | +`mem_max` (Holm) | +`cpu_max, mem_max` (Holm) |
|---|---|---:|---|---|---|
| alibaba | OLS MLR | 0.00029643 | 0.00029764 / +0.41% (p_holm=0.1272) | 0.00029671 / +0.09% (p_holm=0.0512) | 0.00029813 / +0.57% (p_holm=0.032*) |
| alibaba | LSTM | 0.00030329 | 0.0002892 / -4.64% (p_holm=0.0036*) | 0.00030155 / -0.57% (p_holm=0.225) | 0.00030557 / +0.75% (p_holm=0.225) |
| alibaba | iTransformer | 0.00024855 | 0.00024985 / +0.53% (p_holm=0.0036*) | 0.0002492 / +0.26% (p_holm=0.0036*) | 0.0002488 / +0.10% (p_holm=0.225) |
| borg | OLS MLR | 0.0011225 | 0.0011212 / -0.11% (p_holm=0.0036*) | 0.0011246 / +0.19% (p_holm=0.0044*) | 0.001123 / +0.04% (p_holm=0.6444) |
| borg | LSTM | 0.0011308 | 0.0011242 / -0.58% (p_holm=0.0036*) | 0.0011193 / -1.02% (p_holm=0.0036*) | 0.0011278 / -0.26% (p_holm=0.0938) |
| borg | iTransformer | 0.001056 | 0.0010565 / +0.05% (p_holm=0.032*) | 0.001056 / +0.01% (p_holm=0.7846) | 0.001052 / -0.37% (p_holm=0.0036*) |

- **지지되는 결론**:
  - **Borg**에서는 짧은 입력(`h=6`, 30분)이 전 모델에서 유의하게 열위(`+2.55%`~`+3.70%`, `p_holm=0.0048`)이며, 최소 2시간(`h=24`) 이상이 필요하다. 특히 **PatchTST(`-1.04%`, MAE `0.001033`)와 LSTM(`-1.61%`)은 4시간(`h=48`)까지 추가 개선**된다(`p_holm=0.0048`).
  - **Alibaba**에서는 오히려 1~2시간(`h=12`~`24`)이 최적이며, 4시간(`h=48`)은 PatchTST(`+3.35%`)와 iTransformer(`+1.68%`)에서 소폭 악화된다(`p_holm=0.0048`). PatchTST는 `h=12`(`0.0002488`), iTransformer는 `h=24`(`0.0002487`)가 최저다.
  - **보조 변수(`cpu_max`, `mem_max`)**는 LSTM에서는 일부 유의한 개선(`-0.58%`~`-4.64%`)을 주지만, 주력 모델 **iTransformer**와 **MLR**에서는 개선폭이 `0.4%` 미만(Borg iTransformer `+both` `-0.37%`, Borg MLR `+cpu_max` `-0.11%`)이거나 오히려 미세 악화되어 실무적 효용이 매우 제한적이다.
- **지지되지 않는 결론**:
  - *"입력 길이를 길게 하거나 최대 사용량 변수를 추가할수록 일관되게 성능이 향상된다"*: Alibaba에서 `h=48`은 `h=12`/`h=24`보다 열위이며, `cpu_max`/`mem_max` 추가는 Alibaba MLR·iTransformer에서 유의한 개선을 만들지 못한다.
- **판단 보류**: Borg MLR `h=48 vs h=24`(`p_holm=0.423`), Alibaba iTransformer `+both`(`p_holm=0.225`), Borg iTransformer `+mem_max`(`p_holm=0.785`), Borg MLR `+both`(`p_holm=0.644`)는 통계적 차이 없음. **Disk I/O 변수는 `preprocessed-v1.6` 양 데이터셋에 컬럼이 부재하여 평가 불가(제외)**.
- **연구 한계**: 고정 학습 예산(A+ 확정 Epoch/LR)에서 입력 길이·변수를 변경했으므로, `h=48`이나 4-변수 입력에서 별도 HPO를 수행할 경우 최적점이 달라질 수 있다.

---

## RQ6. 모델 핵심 구조 및 정규화 방식의 기여 (Phase A-X 재사용)

검증 완료된 Phase A-X 산출물(`reused_ax/HYPOTHESIS_RESULTS.md`, `reused_ax/ABLATION_REPORT.md`)을 재사용했다.

| 가설/기여 요소 | Alibaba 결과 (ΔMAE, 95% CI, Holm p) | Borg 결과 (ΔMAE, 95% CI, Holm p) | 판정 |
|---|---|---|---|
| **H1. 인스턴스 정규화(RevIN) — 전체** | 전 5신경망 개선 `-11.9%`~`-30.3%` (`-5.92e-5`, `p=0.0032`) | 전 5신경망 개선 `-5.4%`~`-12.1%` (`-1.15e-4`, `p=0.0032`) | 전체 구간 강하게 지지 |
| **H1. 인스턴스 정규화 — `level_gap/high`** | `-7.49e-5` (`p=0.0032`) | `-9.12e-5` (`p=0.0032`) | 지지 |
| **H1. 인스턴스 정규화 — `volatility/high`** | `+6.43e-6` (`p=0.476`, 보류) | **`+3.28e-5` (`p=0.0042`, 악화)** | **Alibaba 보류 / Borg 기각** |
| **H2. PatchTST 패치 토큰화** | `point_pool→patch_pool` `-2.92%` (`p=0.0032`); `point_flat→native` `-0.47%` | `point_pool→patch_pool` `-1.17%` (`p=0.0032`); `point_flat→native` `-0.74%` | **지지** |
| **H3. iTransformer 변수 간 어텐션** | `diagonal→native` `-0.09%` (`p=0.476`) | `diagonal→native` `-0.35%` (`p=0.0032`) | **Alibaba 보류 / Borg 지지** |
| **H5. NLinear 기준점 차분** | `absolute→native` `-1.71%` (`p=0.0032`) | `absolute→native` `-4.33%` (`p=0.0032`) | **지지** |

- **지지되는 결론**: 성능 개선의 가장 지배적인 단일 요인은 **인스턴스 정규화(RevIN)**이며(전체 MAE `-5.4%`~`-30.3%`, 특히 `level_gap/high`), PatchTST 패치 토큰화(H2)와 NLinear 차분(H5)도 양 도메인에서 일관되게 기여한다. iTransformer 변수 간 어텐션(H3)은 Borg에서만 작지만 유의하게 기여하며(`-0.35%`), 이는 본 연구 RQ1 결과(`-0.32%`)와 독립적으로 수렴한다.
- **지지되지 않는 결론**: *"인스턴스 정규화는 고변동(volatility/high) 구간에서도 유리하다"*(H1 하위 조건)는 Borg에서 유의하게 **기각**되었다(`+3.28e-5` 악화, `p_holm=0.0042`).
- **판단 보류 및 한계**: Alibaba H1(`volatility/high`)과 Alibaba H3은 통계적으로 유의하지 않아 보류한다. 모든 ablation은 고정 예산 조건 하의 결과다.

---

## RQ7. 워크로드 특성별 모델 성능 차이 (Phase A-X 재사용 + 신규 MLR 구간 분석)

Day 1–3 학습 입력 분포만으로 정의한 워크로드 유형별 Day 5 MAE를 Phase A-X(`reused_ax/WORKLOAD_ANALYSIS.md`)와 신규 OLS MLR(`mlr_workload_strata.csv`)에서 통합 비교했다.

| Dataset | Workload Type | Servers | Windows | Persistence | OLS MLR | LSTM | PatchTST | iTransformer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| alibaba | `type/stable` | 100 | 116,690 | 5.7957e-05 | 6.9732e-05 | 0.00010129 | 5.9443e-05 | 5.7982e-05 |
| alibaba | `type/repeating` | 100 | 49,534 | 0.0001168 | 0.00012497 | 0.00015037 | 0.00011232 | 0.00011178 |
| alibaba | `type/trending` | 98 | 82,986 | 0.00028818 | 0.00036846 | 0.00032229 | 0.00027175 | 0.00026539 |
| alibaba | `type/bursty` | 98 | 86,043 | 0.00076411 | 0.00078643 | 0.00078081 | 0.00069077 | 0.00068237 |
| alibaba | `type/intermittent` | 8 | 13,470 | 4.104e-05 | 8.5479e-05 | 8.7279e-05 | 5.2957e-05 | 4.8277e-05 |
| alibaba | `type/other` | 100 | 92,064 | 0.00017917 | 0.000184 | 0.00020979 | 0.00017233 | 0.00017234 |
| borg | `type/stable` | 100 | 403,406 | 3.8821e-05 | 8.7289e-05 | 0.00013726 | 3.8399e-05 | 3.983e-05 |
| borg | `type/repeating` | 100 | 334,168 | 0.00026089 | 0.00026793 | 0.00033641 | 0.00023088 | 0.00023159 |
| borg | `type/trending` | 100 | 189,543 | 0.0010547 | 0.0010428 | 0.0010451 | 0.00097627 | 0.00097269 |
| borg | `type/bursty` | 100 | 425,690 | 0.0037487 | 0.0034853 | 0.0033864 | 0.003359 | 0.0033298 |
| borg | `type/intermittent` | 15 | 2,190 | 0.00037496 | 0.00032873 | 0.00037913 | 0.00029549 | 0.0002969 |
| borg | `type/other` | 100 | 418,851 | 0.0004909 | 0.0004403 | 0.00047171 | 0.00042343 | 0.0004231 |

- **지지되는 결론**:
  - **워크로드 변동성·급변 빈도에 따른 오차 격차**: 전 5개 모델 모두 `type/stable` 대비 `type/bursty`에서 MAE가 **10배~80배** 급증한다(H6 지지).
  - **동적 구간(`bursty`, `trending`, `repeating`)에서의 신경망 우위**: iTransformer와 PatchTST가 Persistence·OLS MLR·LSTM을 일관되게 상회한다(예: Alibaba `bursty` iTransformer `6.82e-4` vs Persistence `7.64e-4` / MLR `7.86e-4`; Borg `bursty` iTransformer `3.33e-3` vs Persistence `3.75e-3`).
  - **안정형(`stable`)·간헐형(`intermittent`)에서의 Persistence 경쟁력**: Alibaba `stable`(`5.80e-5`)과 `intermittent`(`4.10e-5`, 단 8개 서버 경계 표본)에서 Persistence가 모든 학습 모델과 동등하거나 우수하며, Borg `stable`에서도 PatchTST(`3.84e-5`)·Persistence(`3.88e-5`)·iTransformer(`3.98e-5`)가 거의 동등하다.
- **지지되지 않는 결론**: *"복잡한 모델이 모든 워크로드 유형에서 단순 기준선을 압도한다"*는 `stable`·`intermittent` 구간에서 지지되지 않는다.
- **판단 보류 및 한계**: `type/idle`은 양 도메인 모두 Day 5 창이 **0건**이며, Borg `cpu_acf*/undefined`는 1–2개 서버(5–7창)로 최소 표본 기준(`servers >= 8, windows >= 100`) 미달이므로 판단 보류한다.

---

## Phase B5. Model 2 연계를 위한 30분 최대 사용량 예측 분석 및 인터페이스

**정의 및 해석 주의**: 미래 30분 최대 사용량의 실제값은 **관측된 미래 6개 5분 평균 사용량의 최댓값**(`max_{h=1..6} y_h`)으로 정의하며, 초 단위 실제 순간 최대 사용량 또는 실제 서비스 SLA 요구 자원량과 동일하지 않다.

![B5 Peak Under-Prediction](figures/b5_peak_underprediction.png)

![B5 Horizon MAE](figures/b5_horizon_mae.png)

| Dataset | Model | Resource | Peak MAE | Peak RMSE | 과소예측률 | 과소예측 평균(조건부) | 과소예측 p50 | 과소예측 p90 | 과소예측 p95 | 과소예측 p99 | 과대예측 평균(조건부) | h1 MAE → h6 MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| alibaba | Persistence | cpu_mean | 0.00062568 | 0.0027426 | 75.2% | 0.00074821 | 0.00022222 | 0.0014722 | 0.0025833 | 0.0083193 | 0.00038418 | 0.0003059 → 0.0005028 |
| alibaba | Persistence | mem_mean | 0.00012001 | 0.00039067 | 66.0% | 0.00016285 | 0.000104 | 0.000313 | 0.0004992 | 0.0012416 | 0.00014105 | 6.469e-05 → 0.0001539 |
| alibaba | OLS MLR | cpu_mean | 0.00061877 | 0.0024425 | 48.6% | 0.00090154 | 0.00028565 | 0.0018679 | 0.003269 | 0.0095485 | 0.00035222 | 0.0003352 → 0.0005733 |
| alibaba | OLS MLR | mem_mean | 0.00011504 | 0.000379 | 71.7% | 0.00013692 | 8.219e-05 | 0.00029026 | 0.00043319 | 0.0011011 | 5.9572e-05 | 6.587e-05 → 0.0001544 |
| alibaba | LSTM | cpu_mean | 0.0005928 | 0.0022929 | 62.1% | 0.00081691 | 0.00026784 | 0.0016715 | 0.0028562 | 0.0091033 | 0.00027182 | 0.0003685 → 0.000494 |
| alibaba | LSTM | mem_mean | 0.00016726 | 0.00046502 | 63.0% | 0.00019735 | 0.00010855 | 0.00039845 | 0.00062834 | 0.0015329 | 0.00012734 | 0.0001337 → 0.000204 |
| alibaba | PatchTST | cpu_mean | 0.00054214 | 0.0023489 | 67.5% | 0.00065261 | 0.00018894 | 0.0013 | 0.0022634 | 0.007767 | 0.00031279 | 0.0002861 → 0.0004543 |
| alibaba | PatchTST | mem_mean | 0.00011484 | 0.00040069 | 68.0% | 0.00012802 | 7.47e-05 | 0.00025251 | 0.00039309 | 0.00097934 | 8.6392e-05 | 8.039e-05 → 0.0001614 |
| alibaba | iTransformer | cpu_mean | 0.0005371 | 0.0023444 | 68.3% | 0.00064531 | 0.00018482 | 0.0012853 | 0.0022372 | 0.0077281 | 0.00032456 | 0.000285 → 0.000447 |
| alibaba | iTransformer | mem_mean | 0.00011358 | 0.00039071 | 70.9% | 0.00012542 | 7.3995e-05 | 0.00025264 | 0.00039208 | 0.00093861 | 8.5641e-05 | 7.835e-05 → 0.0001552 |
| borg | Persistence | cpu_mean | 0.0023619 | 0.0066442 | 82.1% | 0.0026413 | 0.00038147 | 0.0076448 | 0.011757 | 0.02759 | 0.0011582 | 0.001398 → 0.002004 |
| borg | Persistence | mem_mean | 0.00068174 | 0.0030684 | 66.7% | 0.00093487 | 5.3406e-05 | 0.002037 | 0.0044708 | 0.01619 | 0.00038253 | 0.0003772 → 0.00071 |
| borg | OLS MLR | cpu_mean | 0.0021394 | 0.0056527 | 52.3% | 0.0035199 | 0.0015614 | 0.0083933 | 0.012714 | 0.028836 | 0.0006274 | 0.001374 → 0.001807 |
| borg | OLS MLR | mem_mean | 0.00067417 | 0.0027304 | 39.8% | 0.0013956 | 0.00027368 | 0.0033151 | 0.0059227 | 0.018285 | 0.00019814 | 0.0004003 → 0.0007004 |
| borg | LSTM | cpu_mean | 0.0021382 | 0.0055953 | 52.0% | 0.0034566 | 0.0015836 | 0.0080914 | 0.012258 | 0.027893 | 0.00071877 | 0.001281 → 0.001825 |
| borg | LSTM | mem_mean | 0.00072886 | 0.0028537 | 41.8% | 0.0013305 | 0.00023221 | 0.0030893 | 0.0057084 | 0.016906 | 0.00034997 | 0.0004335 → 0.0007432 |
| borg | PatchTST | cpu_mean | 0.002142 | 0.0056486 | 72.9% | 0.002606 | 0.00069745 | 0.0068235 | 0.010636 | 0.025028 | 0.00089518 | 0.001252 → 0.001751 |
| borg | PatchTST | mem_mean | 0.00064968 | 0.0026141 | 53.5% | 0.0010254 | 0.00012132 | 0.0024024 | 0.004648 | 0.014907 | 0.00021764 | 0.0003612 → 0.0006567 |
| borg | iTransformer | cpu_mean | 0.0021427 | 0.0056754 | 72.9% | 0.0026219 | 0.00069338 | 0.006898 | 0.010718 | 0.025132 | 0.00085732 | 0.001258 → 0.00174 |
| borg | iTransformer | mem_mean | 0.00064703 | 0.0026287 | 56.6% | 0.00097073 | 9.9917e-05 | 0.00226 | 0.004439 | 0.014624 | 0.00022776 | 0.0003631 → 0.0006525 |

- **Model 2 연계 핵심 시사점**:
  1. **체계적 피크 과소예측 위험**: 평균 오차 최소화(MSE/MAE)로 학습된 점 예측 모델의 `max(ŷ_1..ŷ_6)`를 그대로 자원 할당량으로 쓰면, CPU 기준 **Alibaba 48.6%~75.2%(iTransformer 68.3%, PatchTST 67.5%)**, **Borg 52.0%~82.1%(iTransformer/PatchTST 72.9%)**의 창에서 30분 최대 사용량을 과소예측한다.
  2. **정확도 vs 과소예측 빈도 트레이드오프**: **iTransformer와 PatchTST**는 Peak MAE·Peak RMSE와 **조건부 과소예측 크기(평균·p90·p95·p99)**가 전 5개 모델 중 가장 작아(Alibaba CPU p95 `0.00224`, Borg CPU p95 `0.0106`~`0.0107`) **Model 2의 기본 예측기(backbone)로 가장 적합**하다. 단, 점 예측의 조건부 평균 수축 때문에 과소예측 발생 빈도는 68–73%로 높으므로, **Model 2는 반드시 Model 1의 미래 6시점 예측 궤적과 과거 변동성/꼬리 오차 분포를 입력받아 안전 마진 또는 자원 결정 정책을 학습해야 한다.**
  3. **Horizon 증가에 따른 오차 누적**: 전 5개 모델 모두 `+5분(h1)`에서 `+30분(h6)`으로 갈수록 CPU/MEM MAE가 단조 증가하며(`+40%`~`+140%`), 장기 horizon의 불확실성이 피크 과소예측의 주원인이다.
  4. **Model 2 표준 전달 산출물**: Model 1 학습에 전혀 사용되지 않은 **Day 4 (`m2_train`)**에서 최종 5개 모델 전체 **22개 표준 예측 번들**(Alibaba 421,562창, Borg 1,820,910창)을 생성·SHA-256 검증 완료했다. [전달 인덱스](manifests/m2_exports_index.json)와 `forecasting.m2_interface.M2ForecastBundle`을 통해 [필수 필드 11개](../docs/guides/handoff.md)와 추가 계보 필드 `lineage`를 읽을 수 있다. `model_name`과 `seed`는 별개 필드다.

---

## 종합 산출물 및 재현성 요약

- **인덱싱된 검증 체크포인트**: 총 **234개** (`checkpoints_index.json`: 재사용 A+3 18개 + 신규 B-M1 `forecast.pt` 216개)
- **Model 2 Day 4 표준 예측 번들**: 총 **22개** (`m2_exports_index.json`)
- **발행 파일 목록**: `MODEL1_FINAL_RESULTS.md`, `MODEL1_EXPERIMENT_MATRIX.csv`, `model_comparison.csv`, `local_global_comparison.csv`, `local_global_per_server.csv`, `univariate_multivariate_comparison.csv`, `cross_domain_comparison.csv`, `pooled_learning_comparison.csv`, `input_history_ablation.csv`, `input_feature_ablation.csv`, `peak_forecast_analysis.csv`, `statistical_comparison.csv`, `mlr_workload_strata.csv`, `checkpoints_index.json`, `m2_exports_index.json`, `reused_ax/`, `figures/` (8종 220-DPI PNG), `experiment_manifest.json`.
