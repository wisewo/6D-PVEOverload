# 가설별 검증 결과

차이는 처리군 MAE에서 대조군 MAE를 뺀 용량 분율이다.

| 데이터셋 | 가설 | 판정 | 비교 및 구간 | 효과 | 서버 bootstrap 95% CI | Holm p |
|---|---|---|---|---:|---|---:|
| alibaba | H1 | 판단 보류 | five_model_normalization all | -5.9212e-05 | -6.4699e-05 ~ -5.4647e-05 | 0.0032 |
| alibaba | H1 | 판단 보류 | five_model_normalization volatility/high | 6.4345e-06 | -5.8227e-06 ~ 1.6965e-05 | 0.476 |
| alibaba | H1 | 판단 보류 | five_model_normalization level_gap/high | -7.4939e-05 | -8.6361e-05 ~ -6.5459e-05 | 0.0032 |
| alibaba | H2 | 지지 | architecture all | -7.7099e-06 | -9.9884e-06 ~ -6.1632e-06 | 0.0032 |
| alibaba | H3 | 판단 보류 | architecture all | -2.2382e-07 | -5.8227e-07 ~ 1.4307e-07 | 0.476 |
| alibaba | H4 | 지지 | mixer_noninferiority all | -6.1861e-05 | -7.2259e-05 ~ -5.4012e-05 | 0.0032 |
| alibaba | H5 | 지지 | architecture all | -5.5067e-06 | -8.337e-06 ~ -2.788e-06 | 0.0032 |
| alibaba | H6 | 지지 | model_by_volatility volatility/high | -3.6666e-05 | -5.4066e-05 ~ -2.2943e-05 | 0.0032 |
| borg | H1 | 기각 | five_model_normalization all | -0.00011481 | -0.00012081 ~ -0.00011002 | 0.0032 |
| borg | H1 | 기각 | five_model_normalization volatility/high | 3.2802e-05 | 1.4034e-05 ~ 4.7953e-05 | 0.0042 |
| borg | H1 | 기각 | five_model_normalization level_gap/high | -9.1235e-05 | -0.0001056 ~ -7.9685e-05 | 0.0032 |
| borg | H2 | 지지 | architecture all | -1.254e-05 | -1.3689e-05 ~ -1.1544e-05 | 0.0032 |
| borg | H3 | 지지 | architecture all | -3.7032e-06 | -4.7428e-06 ~ -2.7422e-06 | 0.0032 |
| borg | H4 | 지지 | mixer_noninferiority all | -0.00013842 | -0.00014593 ~ -0.00013232 | 0.0032 |
| borg | H5 | 지지 | architecture all | -4.9953e-05 | -5.1782e-05 ~ -4.815e-05 | 0.0032 |
| borg | H6 | 지지 | model_by_volatility volatility/high | 7.0415e-05 | 3.992e-05 ~ 9.7897e-05 | 0.0032 |
