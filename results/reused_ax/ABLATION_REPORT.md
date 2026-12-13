# Ablation 결과

A+ 학습 361건, A-X 248개 노드, A4 재사용 3개.
고정 예산에서의 결과이며 seed 변동은 표본 표준편차(ddof=1)로 표시한다. 파라미터 수와 시간·메모리는 두 ablation CSV에 있다. 과거 A4 시간과 메모리 미기록 값은 빈칸이다. A+ 재학습 시간에는 데이터 준비와 체크포인트 검증이 포함된다. A-X 학습 시간에는 최적화와 입력 staging이 포함된다. 추론 시간은 전송·모델·CPU 반환을 동기화해 측정한다. Worker별 GPU와 패키지 정보는 manifest에 있다.
두 ablation CSV의 initial_train_mse, final_train_mse, last_epoch_mse_change는 고정 예산 안에서의 최적화 경과를 나타낸다. 마지막 MSE가 감소하더라도 추가 epoch의 Day 5 이득은 여기서 추정할 수 없다.
Patch 공통 head도 토큰 수, 위치 임베딩, FLOP와 수용영역은 다르다. 채널 결합 대조는 동일한 개수의 활성 계수를 갖지만 비선형 기저의 입력이 다르다. TSMixer time-only의 공동 LayerNorm은 변수 정보를 전달한다. 서버 bootstrap은 두 도메인 내부 불확실성만 나타내며 새로운 날짜나 시스템에 대한 보장은 없다.
전체 결과 및 반대 방향의 결과는 [가설별 결과](HYPOTHESIS_RESULTS.md)와 [통계 비교](statistical_comparison.csv)에 있다.
A-X 당시 승인 대기 중인 B는 576건(기존 대비 +453), C는 140건(+0)이었다. 당시 계획은 A+ 확정 전문가 11종을 사용한다. 승인 정보는 비공개이며, 원래 계획의 위치와 실제 후속 실행은 [연구 이력](../../docs/history/README.md)에서 확인할 수 있다.

| 도메인 | 대조군 → 처리군 | ΔMAE | 95% CI | 상대 변화 |
|---|---|---:|---|---:|
| alibaba | lstm/native → lstm/norm_toggle | -4.9928e-05 | -5.6212e-05 ~ -4.4905e-05 | -16.462% |
| alibaba | transformer/native → transformer/norm_toggle | -5.1432e-05 | -5.9891e-05 ~ -4.4832e-05 | -16.56% |
| alibaba | patchtst/norm_toggle → patchtst/native | -0.0001095 | -0.00011703 ~ -0.00010325 | -30.293% |
| alibaba | itransformer/norm_toggle → itransformer/native | -5.175e-05 | -5.6888e-05 ~ -4.7099e-05 | -17.233% |
| alibaba | tsmixer/norm_toggle → tsmixer/native | -3.3447e-05 | -3.7956e-05 ~ -2.9361e-05 | -11.854% |
| alibaba | patchtst/point_flat → patchtst/native | -1.1974e-06 | -2.1259e-06 ~ -4.0178e-07 | -0.47298% |
| alibaba | patchtst/point_pool → patchtst/patch_pool | -7.7099e-06 | -9.9884e-06 ~ -6.1632e-06 | -2.9214% |
| alibaba | patchtst/native → patchtst/channel_mix | 5.857e-07 | 3.1428e-07 ~ 8.39e-07 | 0.23245% |
| alibaba | patchtst/channel_control → patchtst/channel_mix | -1.5975e-06 | -2.0234e-06 ~ -1.2202e-06 | -0.62857% |
| alibaba | itransformer/diagonal → itransformer/native | -2.2382e-07 | -5.8227e-07 ~ 1.4307e-07 | -0.089972% |
| alibaba | tsmixer/time_only → tsmixer/native | -1.1067e-06 | -1.5377e-06 ~ -7.3987e-07 | -0.44299% |
| alibaba | tsmixer/independent → tsmixer/time_only | -2.3509e-06 | -2.8997e-06 ~ -1.7924e-06 | -0.93229% |
| alibaba | nlinear/absolute → nlinear/native | -5.5067e-06 | -8.337e-06 ~ -2.788e-06 | -1.7124% |
| alibaba | transformer/native → transformer/mean_pool | 0.00013464 | 0.00012471 ~ 0.000145 | 43.352% |
| borg | lstm/native → lstm/norm_toggle | -6.0846e-05 | -7.0939e-05 ~ -5.248e-05 | -5.3809% |
| borg | transformer/native → transformer/norm_toggle | -0.00014335 | -0.00015074 ~ -0.0001375 | -11.754% |
| borg | patchtst/norm_toggle → patchtst/native | -0.0001358 | -0.00014067 ~ -0.00013201 | -11.328% |
| borg | itransformer/norm_toggle → itransformer/native | -0.00014569 | -0.00015345 ~ -0.00013935 | -12.124% |
| borg | tsmixer/norm_toggle → tsmixer/native | -8.8353e-05 | -9.2758e-05 ~ -8.4293e-05 | -7.555% |
| borg | patchtst/point_flat → patchtst/native | -7.9256e-06 | -9.1538e-06 ~ -6.8008e-06 | -0.74008% |
| borg | patchtst/point_pool → patchtst/patch_pool | -1.254e-05 | -1.3689e-05 ~ -1.1544e-05 | -1.1688% |
| borg | patchtst/native → patchtst/channel_mix | -4.0631e-07 | -1.0254e-06 ~ 1.7977e-07 | -0.038223% |
| borg | patchtst/channel_control → patchtst/channel_mix | 1.0883e-07 | -2.8974e-07 ~ 4.9046e-07 | 0.010243% |
| borg | itransformer/diagonal → itransformer/native | -3.7032e-06 | -4.7428e-06 ~ -2.7422e-06 | -0.34946% |
| borg | tsmixer/time_only → tsmixer/native | 2.298e-06 | 1.7286e-06 ~ 2.8632e-06 | 0.21301% |
| borg | tsmixer/independent → tsmixer/time_only | -3.1518e-06 | -3.9412e-06 ~ -2.4606e-06 | -0.29131% |
| borg | nlinear/absolute → nlinear/native | -4.9953e-05 | -5.1782e-05 ~ -4.815e-05 | -4.3283% |
| borg | transformer/native → transformer/mean_pool | 0.00021077 | 0.00020294 ~ 0.00021784 | 17.283% |
