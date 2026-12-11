# Phase A 실험 계약

`RUN_EXPERIMENTS_V2.cmd`가 현재 브랜치의 커밋과 설정 해시를 고정하고 로컬 ClearML Controller를 시작한다. 이 실습실에서 확인한 훈련 Queue는 `lab-poc`이며 `services` 전용 Worker가 없다. Git, Python, 실습실 ClearML 계정 설정을 사용한다. Controller 프로세스와 PC는 실행 중에 유지한다. 재실행 시 같은 실행 디렉터리의 잠금, 상태 파일, 이름이 일치하는 원격 Task를 이용해 이어서 진행한다. 자동 보고서는 `results_v2/<commit>-<config hash>/report.md`에 생성된다.

| 단계 | 모델·데이터셋당 예산 | 학습 및 검증 창 | 선택 |
|---|---|---|---|
| A1 · 18 | c00, 1 seed, 1 epoch 또는 3 rounds/head | Day 1–2에서 2,048개, Day 3에서 512개 | 18건 모두 artifact 검증 |
| A2 · 216 | 12개, 1 seed, 최대 10 epochs 또는 64 rounds/head | 16,384개 및 4,096개 고정 표본 | 모델·데이터셋별 Day 3 MAE 상위 2개 |
| A3 · 72 | 상위 2개, 각 2 seeds, A2와 동일한 상한 | Day 1–2 및 Day 3의 전체 창 | 두 seed의 MAE 산술평균 최저 설정 |
| A4 · 54 | 확정 설정, 3 seeds | Day 1–3 전체 재학습 | A3 최적 epoch/각 head round의 중앙값을 반올림 |

Persistence와 Moving Average는 같은 예측 인터페이스의 무학습 비교 모델이다. 9개 학습 모델은 각자 12회 탐색한다. CPU·메모리 평균값을 함께 입력하고 5분 시점 24개에서 다음 6개를 직접 예측한다. 학습 손실은 표준화 MSE이며 LightGBM은 각 예측 시점과 자원별 제곱오차 회귀를 사용한다. 검증 예측은 원 단위로 복원하고 [0,1]로 제한한다. 각 자원·시점별 창 평균 절대오차에 동일한 가중치를 둔다. 동점이면 후보 ID가 앞선 설정을 고른다. 신경망은 strict improvement 기준 patience 2, LightGBM은 head별 patience 8을 쓴다. 신경망은 첫 최저 epoch, 트리는 각 head의 최저 round를 보존한다. A4는 Day 3을 학습에 포함하므로 별도의 검증 점수가 없다.

## 날짜와 데이터 계보

완료된 v1.6 Dataset `dc52fbf80e964b7da2097d73d233b757`의 기존 SHA-256 검증 및 Worker 캐시를 재사용한다. v1 로더와 캐시 키를 만드는 코드는 기준 브랜치 그대로 사용한다. 학습 프로세스는 `samples_m1_train.npy`만 열고 6개 정답이 한 날짜 안에서 끝나는지 확인한다. 앞선 날의 과거 입력은 허용한다. 정규화는 해당 학습일의 실제 관측 행에 행당 한 표를 주고, 채움 행은 제외한다. 기존 manifest의 Day 1–3 통계는 HPO에 부적합하다. 데이터셋별 고정 표본은 비복원 추출 후 원본 시작 행 순서로 정렬하며 모델·seed 전체에서 표본과 통계 해시를 대조한다.

| 데이터셋 | Day 1+2 학습 창 | Day 3 검증 창 | Day 1–3 재학습 창 |
|---|---:|---:|---:|
| Alibaba | 798,992 | 418,311 | 1,217,303 |
| Borg | 3,449,516 | 1,830,517 | 5,280,033 |

Day 4는 후속 Router 학습, Day 5는 정책 검증에 배정한다. Day 6은 v1에서 이미 평가한 테스트로, 후속 재평가 보고서에도 그 사용 이력을 표시한다.

## 문헌 설정과 이번 탐색

아래 값은 각 저자가 공개한 특정 실험 또는 프로그램 기본값이다. `experiment_config.yaml`에 프로젝트의 실제 9×12 설정을 정의한다. 후보 번호는 preset 우선, 각 preset 내 learning rate 순서인 c00–c11이다. 신규 모델의 초기점은 24→6과 두 입력 채널에 맞추어 조정했다.

| 근거 | 공개된 참고값 | 프로젝트 초기점 및 변경 이유 |
|---|---|---|
| Rossi 등, Alibaba 2018 이변량 | 288→2, LSTM 32, batch 256, RMSprop 0.001, 최대 2,000 epochs, patience 50. 공개 구성에는 convolution도 있다. | LSTM c03은 hidden 32, batch 256, RMSprop 0.001을 사용한다. v1 LSTM 구조를 유지하고 6개 미래 값을 직접 예측한다. c00은 기존 Adam 0.001, 128×2, dropout 0.1, batch 256이다. [논문](https://doi.org/10.1007/s10586-024-04933-2) · [저자 설정 CSV](https://github.com/andreareds/TowardsUncertaintyAwareWorkloadPrediction/blob/efdd0b15660b05ff65df84a1e25537f65e377d1a/hyperparams/bivariate/BILSTM-ali18-w288-h2.csv) |
| Vanilla Transformer, v1 기준 | 24→6, 128×2, heads 4, FFN 256, dropout 0.1, Adam 0.001, batch 256, clip 1, 10 epochs | c00으로 보존하고 c03–c11은 32/64 차원과 1/2층으로 비용을 비교한다. A2/A3는 사전 명시된 early stopping을 적용한다. [기준 브랜치 설정](https://github.com/wisewo/6D-PVEOverload/blob/8131fa45723af4a7c237b13afa111299b953ab74/MODEL1_SETUP.md) |
| LTSF-Linear | DLinear 분해 kernel 25, NLinear는 채널별 마지막 관측값을 빼고 더한다. 공유 및 개별 선형층을 지원한다. | 24개 이력에 맞추어 kernel 3/7/13을 비교한다. NLinear는 공유 여부와 batch 256/1024를 비교한다. 두 모델 모두 lr 0.0003/0.001/0.003. [논문](https://arxiv.org/abs/2205.13504) · [DLinear](https://github.com/cure-lab/LTSF-Linear/blob/main/models/DLinear.py) · [NLinear](https://github.com/cure-lab/LTSF-Linear/blob/main/models/NLinear.py) |
| LightGBM | 공식 기본 lr 0.1, leaves 31, min_data_in_leaf 20, max_bin 255 | c00은 lr 0.05, leaves 31, min_data 20, max_bin 127이다. 매트릭스를 한 번 binning하고 12개 direct head를 순차 학습해 전체 Borg에서도 메모리 사용을 제한한다. [공식 파라미터](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html) |
| TCN | adding problem의 길이 400, kernel 7, 8 levels, hidden 30, dropout 0, Adam 0.004, batch 32 | c00은 kernel 3, dilation 1/2/4, 블록당 두 convolution, hidden 32, dropout 0.1, lr 0.001이다. 수용 영역 29가 이력 24를 포함한다. [논문](https://arxiv.org/abs/1803.01271) · [공식 실험](https://github.com/locuslab/TCN/blob/master/TCN/adding_problem/add_test.py) |
| TSMixer | weather 512→96, 4 blocks, ff_dim 32, dropout 0.3, lr 0.0001 | c00은 2 blocks, ff_dim 32, dropout 0.1, lr 0.001이다. c04는 weather의 층수·너비·dropout·lr을 짧은 이력에서 비교한다. 시간·변수 MLP, 학습 가능한 LayerNorm, 입력 창별 비 affine 표준화를 사용한다. [논문](https://arxiv.org/abs/2303.06053) · [공식 실행 설정](https://github.com/google-research/google-research/blob/master/tsmixer/tsmixer_basic/run_tuned_hparam.sh) |
| iTransformer | ECL 96→96, 321변수, 3층, d_model/d_ff 512/512, batch 16, lr 0.0005 | 변수를 토큰으로 사용한다. c00은 두 토큰에 2층, 32/64, heads 4, lr 0.0005다. [논문](https://arxiv.org/abs/2310.06625) · [공식 ECL 설정](https://github.com/thuml/iTransformer/blob/main/scripts/multivariate_forecasting/ECL/iTransformer.sh) |
| PatchTST | ETTh1 336→96/192/336/720, patch/stride 16/8, 3층, heads 4, hidden 16, FFN 128, dropout 0.3, batch 128, lr 0.0001 | c00은 이력 24에서 patch/stride 6/3, 2층, hidden 16, FFN 64, dropout 0.1, lr 0.0001이다. c03은 8/4와 저자의 3층/FFN 128도 비교한다. 채널별 가중치를 공유한다. [논문](https://arxiv.org/abs/2211.14730) · [공식 ETTh1 설정](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/scripts/PatchTST/etth1.sh) |
| Google Tuning Playbook | 병렬 탐색의 사전 예산, 탐색·확정 단계 구분, seed 변동 평가를 설명한다. 저차원에서는 grid도 허용한다. | 구조·학습 preset 4개 × lr 3개의 비적응식 탐색을 고정했다. A3에서 두 seed와 전체 자료로 순위를 다시 계산한다. 12회 및 2/3 seed는 이 프로젝트의 예산이다. [Playbook](https://github.com/google-research/tuning_playbook) |

## 복구와 결과

Controller는 생성 전 의도와 enqueue 전 Task ID를 디스크에 기록한다. 전송 실패나 Worker 유실을 확인하면 최대 두 번 재시도한다. 신경망은 완료된 epoch의 모델·optimizer·최적 가중치에서, 트리는 마지막으로 완료된 head에서 복구한다. 학습 순서와 dropout 난수는 epoch seed로 복원된다. 코드·표본·통계가 달라진 체크포인트는 거부한다. 의존성 오류, 비정상 수치, 누락된 결과, 해시 불일치는 해당 실행에 기록되고 후속 제출을 중지한다.

각 run에는 원자적으로 갱신한 상태와 이전 상태, 설정 사본, 작업별 metrics JSON 및 모델, 집계 CSV, 보고서와 단계별 ZIP이 있다. ZIP은 상태·설정·보고서를 보관한다. 모델은 SHA-256과 함께 로컬 작업 폴더와 원격 ClearML artifact에 저장된다. 다음 단계 직전 로컬 파일을 다시 검증한다. 다른 SHA 또는 다른 설정의 결과는 별도 run으로 수집된다.

Windows Agent의 pip wheel 캐시 디코더에서 관측된 `msgpack/MemoryError`는 설치 단계의 자원 부족으로 진단한다. 이 오류에는 90초부터 재시도 간격을 두고 v1 가상환경 캐시 키를 사용한다. 실행 전 두 경로 모두 `requirements_v2.txt`의 모든 패키지 버전을 검사한다. GPU 메모리 부족과 패키지 버전 불일치는 실험을 중단한다.

## 후속 연구 인터페이스

- `PhaseData.view(days, history, horizon, inputs, targets, cap, seed)`에서 입력 길이·변수·목표를 정한다. 학습일·검증일을 구분하고 `PhaseData(cache, server=...)`로 서버별 모형을 구성한다. 시계열 단변량 모델은 목표 채널을 입력에 포함한다.
- 통합 학습은 `followup_v2.pooled_training`으로 여러 학습 도메인의 창과 행 가중 통계를 받는다. Cross-domain 평가는 원본 도메인 체크포인트의 `load_forecast`를 대상 도메인의 물리 단위 입력에 적용한다.
- `model_registry.load_forecast`는 v1 신경망 체크포인트와 v2 모델을 같은 물리 단위 예측 인터페이스로 연다. `followup_v2.decision_forecasts`는 기존 decision cohort의 관측 이력만 받아 Oracle/Router/Allocation 평가용 전문가별 예측을 같은 순서로 생성한다. 정책 학습·검증과 기존 Day 6 재평가는 후속 단계이다.
