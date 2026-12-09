# Model 1 — 초기 구현 및 실행

- v1.6 캐시와 ClearML Dataset ID를 기존 원격 데이터 로더에서 재사용한다.
- 24개 입력 창(2시간) -> 6개 예측 창(30분), 기본 타깃은 창 평균 CPU/Memory.
- persistence / moving_average / lstm / transformer. mode=cpu,mem,joint.
- 기본 입력은 평균만 사용한다. use-max=1은 해당 자원의 최대값도 입력에 추가한다(별도 실험 옵션, 타깃은 평균 유지).
- LSTM: hidden=128, layers=2, dropout=0.1, unidirectional. Transformer: encoder only, d_model=128, layers=2, heads=4, ffn=256, GELU, learned positional encoding, dropout=0.1. 둘 모두 마지막 hidden representation에서 6개 시점을 직접 출력한다.
- 초기 학습 설정: Adam, lr=0.001, batch=256, 10 epochs, normalized MSE, gradient clip=1.0, seed=20261209. 이동평균 기본 창은 24(2시간). 아직 튜닝하지 않은 값.
- 단독/공동 학습은 m1_train만 사용한다. 공동 학습은 원본 샘플 수 비례로 섞으며 training-only pooled moments로 표준화한다. 공동 학습과 단독 학습은 샘플 수 차이가 있으므로 이를 기록하고 후속 통제 실험을 설계해야 한다.
- 검증(val)은 학습 완료 후 고정 모델에서만 수행한다. 검증 값으로 epoch 선택하지 않는다. m2_train 및 test의 입력/정답은 본 entry point에서 읽지 않는다.
- MAE/RMSE는 역표준화 후 [0,1]로 자른 용량 비율 기준, 자원별/예측 시점별로 보고한다. 0.01은 1%p에 해당한다.
- 첫 실행은 smoke=1: 데이터셋당 최대 학습 샘플 8,192개, 검증 샘플 2,048개, 1 epoch. 최종 실험 결과로 사용할 수 없다.
- smoke=0은 기본으로 전체 m1_train, 전체 val을 사용한다. train-cap-per-dataset>0은 별도 통제 실험용이다.
- checkpoint 및 metrics JSON은 ClearML Task artifact로 업로드된다. baseline에는 학습 파라미터가 없어 metrics만 업로드한다.
- 아직 Model 2 전달용 예측 export와 test 평가 entry point는 구현하지 않았다.

## 검증

    python -m unittest discover -s tests -v

## 첫 원격 학습 (기존 SUBMIT_REPO.cmd)

Queue: lab-poc
Git branch: 이 코드가 포함된 브랜치 (commit SHA로 고정)
Entry point: train_model1.py
Task type: training
Script already calls Task.init(): y

Parameters (key=value):

    model=lstm
    mode=joint
    train-datasets=alibaba
    smoke=1
    batch-size=256
    device=cuda

로그에서 CUDA GPU, EPOCH_DONE, model1_metrics/model1_checkpoint artifact,
MODEL1_SMOKE_PASS를 확인한다. 이후 동일 commit으로 transformer smoke와
전체 데이터 학습을 제출한다. 현재 브랜치의 PyTorch 의존성은 실습실에서
검증했던 2.8.0+cu128에 고정하므로 CUDA wheel 설치/Agent 호환성을 확인한다.
