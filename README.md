# 6D-PVEOverload · Model 1

Alibaba와 Borg의 워크로드별 CPU·메모리 사용률을 예측한다. Model 1은 과거 2시간을 보고 미래 30분을 예측한다. Model 2는 이 예측을 전달받아 별도 정책 연구에 사용한다.

**[최종 연구 결과와 그래프 8종](results/MODEL1_FINAL_RESULTS.md)** · [모델 비교표](results/tables/model_comparison.csv) · [RQ별 자료](results/README.md) · [실험 매트릭스](results/tables/MODEL1_EXPERIMENT_MATRIX.csv)

## 처음 실행하기

저장소 루트에서 실행한다. 아래 PowerShell 예시는 가상환경의 Python을 활성화한 상태를 가정한다. Git, 64비트 Python, 충분한 디스크 공간이 필요하다. [환경 안내](docs/guides/environment.md)에서 일반 실행, 원래 GPU 실험, 검증 PC를 구분한다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m forecasting --help
python -c "import numpy as np; np.save('example.npy', np.linspace(0, 1, 48, dtype='f').reshape(1, 24, 2))"
python -m forecasting predict --input example.npy
```

마지막 명령은 데이터셋과 가중치 없이 Persistence로 마지막 CPU·메모리 쌍을 6번 반복한다. 예제는 빈 작업 경로에서 한 번 실행한다. `example.npy`는 합성 입력이다. 일반 실행은 ClearML 계정이나 서버 연결을 요구하지 않는다.

## 입력과 평가 기준

`preprocessed-v1.6`의 5분 간격 창을 사용한다. 한 표본은 같은 워크로드·세그먼트의 연속된 창들이다. 축은 배치, 시간, 자원 순서이고 자원은 `cpu_mean`, `mem_mean` 순서다. 값은 서버 용량 대비 비율이다.

| 단계 | Model 1 · 사용량 예측 | Model 2 · 자원 할당 |
|---|---|---|
| 학습 | 1~2일차 | 4일차에 학습형 정책 훈련 |
| 검증 | 3일차에 모델 및 하이퍼파라미터 선정 | 5일차에 정책 설정 선택 및 할당량 보정 |
| 테스트 | **5일차**에 확정된 5개 모델의 예측 오차 비교 | **6일차**에 할당 정책의 위반율과 여유율 평가 |

3일차 검증을 마친 뒤 확정한 설정으로 1~3일차 전체를 다시 학습했다. 자원 할당 실험에는 3일차 검증에서 선정한 PatchTST를 고정하고 4~6일차의 예측값을 생성했다. 5일차 테스트에서 iTransformer의 MAE가 더 낮았지만 이 결과로 할당 실험용 모델을 다시 선정하지 않았다.

공통 데이터 파일의 `val`(5일차)과 `test`(6일차)는 Model 2의 단계에 맞춘 이름이다. 5일차는 Model 1의 테스트와 Model 2의 검증을 겸한다.

| 날짜 | 파일 분할 키 | 역할 |
|---|---|---|
| Day 1–3 | `m1_train` | 최종 모델 학습 및 실제 관측행의 정규화 통계 |
| Day 4 | `m2_train` | Model 2 학습에 쓸 예측 생성 |
| Day 5 | `val` | Model 1 테스트 · Model 2 검증 및 보정 |
| Day 6 | `test` | Model 2 테스트. Model 1 단독 실행에서는 이 날짜의 지표를 산출하지 않음 |

입력 `[N,24,2]`에는 규약에 따라 채운 행이 허용된다. 정답 `[N,6,2]`는 하루 안의 실제 관측만 사용한다. 과거 입력은 날짜 경계를 넘을 수 있다. 

**평가 범위.** 여기서 테스트는 최종 실험에서 모델과 설정을 고정한 후 성능을 측정한 단계를 뜻한다. 5일차는 v1과 A-X, 6일차는 v1에서도 평가에 사용됐다. 따라서 연구 전 과정을 통틀어 처음 평가한 데이터라는 의미는 아니다.

## 모델 선택과 실행

[데이터·체크포인트 복구](docs/guides/assets.md) 후 `M1_ASSETS`를 복구 루트로 지정한다. 코드, 합성 예제, 결과표와 그림은 이 저장소에서 바로 이용할 수 있다. 원자료, 학습 가중치와 Day 4 예측 배열은 별도 접근 권한이 필요한 로컬 백업에 있으며 공개 다운로드 URL은 아직 없다. 기존 번들을 읽으려면 `M1_BACKUP`도 백업 루트로 지정한다.

| `--model` | 최종 구현 | 학습 |
|---|---|---|
| `persistence` | 마지막 관측값 반복 | 없음 |
| `mlr` | 절편을 포함한 [OLS 다중 선형 회귀](forecasting/ols.py) | CPU, 고정 해법 |
| `lstm` | DirectLSTM | A+3 고정 예산 |
| `patchtst` | PatchTST | A+3 고정 예산 |
| `itransformer` | ITransformer | A+3 고정 예산 |

[모델 정의](forecasting/models.py)와 [도메인별 학습 설정](configs/final.json)을 참조한다. `--dataset`은 `alibaba` 또는 `borg`다. 신경망에만 `--seed`를 지정한다. 기본은 `20261209`이며 `20261210`과 `20261211`도 지원한다. 다음은 복원된 가중치를 이용하는 예다.

```powershell
python -m forecasting verify
python -m forecasting predict --dataset borg --model patchtst --seed 20261210
python -m forecasting evaluate --dataset alibaba --model mlr --smoke
python -m forecasting bundle --dataset borg --model lstm
```

`predict`에 `--input`이 없으면 Day 5 첫 창을 사용한다. `evaluate`는 한 모델·한 seed의 Day 5 지표를 JSON으로 출력한다. `--smoke`는 64개 창만 읽어 동작을 확인한다. 발행 표에는 신경망 3개 seed를 집계했다.

### 새 학습과 로컬 가중치

새 출력 폴더를 사용한다. 다음은 64개 학습 창으로 제한한 실행이다. `--smoke`를 빼면 확정된 예산으로 학습하거나 Day 5 전체를 평가한다. 신경망의 GPU 실행에는 `--device cuda`를 지정한다.

```powershell
python -m forecasting train --dataset alibaba --model lstm --smoke --out runs/lstm-check
python -m forecasting predict --dataset alibaba --model lstm --checkpoint runs/lstm-check/forecast.pt
python -m forecasting evaluate --dataset alibaba --model lstm --checkpoint runs/lstm-check/forecast.pt --smoke
```

소규모 점검 결과는 연구 결과로 사용하지 않는다. `--checkpoint`를 생략하면 [공식 인덱스](results/manifests/checkpoints_index.json)의 해당 전역 모델을 찾아 SHA-256을 대조한다. [Model 2 전달 방법](docs/guides/handoff.md)은 Day 4 번들 생성과 11개 필드를 설명한다.

## 연구 재현과 저장소 구조

| 경로 | 내용 |
|---|---|
| [forecasting](forecasting/) | 데이터 준비, 모델, 학습, 평가, 추론 및 전달 API |
| [configs](configs/) | 확정 하이퍼파라미터와 용도별 추가 의존성 |
| [experiments](experiments/) | 백업에서 검증한 당시 코드를 이용하는 오프라인 재발행 |
| [results](results/) | 최종 보고서, 표, 그림, 정제한 인덱스와 SHA-256 |
| [docs/research](docs/research/plan.md) | 실험 전 연구 계획 |
| [docs/history](docs/history/README.md) | 실행 SHA, 과거 문서와 공유 코드, [파일별 처리 원장](docs/history/migration.csv) |
| [docs/guides](docs/guides/) | 설치, 자산 복구, Model 2 연계 |
| [tests](tests/) | 합성 데이터 회귀 검사와 실제 복원본 대조 |

[전체 연구 재현 절차](experiments/README.md)에는 Phase A부터 A+·A-X·B-M1까지의 실행 경로와 RQ별 입력을 기록했다. 기존 측정값으로 표와 그림만 재생성하려면 분석 환경과 복원본을 준비한 후 `python experiments/replay.py --out ../private-replay`를 실행한다. 출력은 원본 계보가 들어 있는 비공개 자료다.

[검증 방법](docs/guides/environment.md)을 따라 `python -m pytest -q`로 기본 테스트를 실행할 수 있다. 공개 저장소에는 원자료, 전체 가중치, 대형 배열, 실행 자격 증명, Model 2 정책 구현을 포함하지 않는다.
