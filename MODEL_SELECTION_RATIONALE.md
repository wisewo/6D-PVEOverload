# 워크로드 설계 가설과 모델 선정 근거

Phase A에서 관찰한 Day 3 순위와 예산 상한 도달 사례를 바탕으로 세운 **후속 검증 가설**이다. 최초 연구 계획의 사전 등록으로 해석할 수 없다. A에서 관측된 차이는 후보 전체의 성능 차이다. 개별 구조가 차이를 일으켰는지는 A-X의 통제 비교로 평가한다. 목표는 입력 이력만으로 식별할 수 있는 조건과 예측 오차의 관계를 밝히는 것이다.

## 근거와 검증 범위

| 모델 | 선행 연구의 문제와 구조 | 프로젝트 구현, 선정 근거와 검증 |
|---|---|---|
| Persistence, Moving Average | 단순 예측 기준선. 특정 논문이나 학습 구현을 전제로 하지 않는다. | 마지막 사용량 또는 24개 관측 평균을 6회 반복한다. 안정적인 Task에서 모델의 추가 이득을 정량화한다. Day 3 동일 표본과 X3 H6 비교에 포함한다. |
| LSTM | 긴 시간 간격의 기울기 학습을 위해 기억 셀과 게이트를 도입했다. [원문](https://pubmed.ncbi.nlm.nih.gov/9377276/) · [저자 자료](https://people.idsia.ch/~juergen/lstm/) | 프로젝트는 현대 PyTorch LSTM의 최종 상태에서 CPU·메모리 6시점을 직접 예측한다. 원 논문은 이 예측 head를 시험하지 않았다. 순환 모델도 수준 변화에 민감한지 X1 H1, 유형별 H6에서 조사한다. [사용한 라이브러리 구현](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) |
| Vanilla Transformer | 번역을 위한 위치 표현과 다중 head attention의 encoder-decoder를 제시했다. [원문](https://arxiv.org/abs/1706.03762) · [저자 구현](https://github.com/tensorflow/tensor2tensor) | 학습된 위치 벡터와 encoder를 사용하고 마지막 토큰에서 직접 예측한다. X1은 정규화 효과, X2의 평균 pooling 대조는 이력 요약 민감도, X3는 H6를 평가한다. |
| PatchTST | 단변량 패치 토큰을 채널마다 공유 Transformer로 처리해 긴 과거 패턴을 학습한다. [원문](https://arxiv.org/abs/2211.14730) · [공식 구현](https://github.com/yuqinie98/PatchTST) | 이력은 24개이고 우측 stride만큼 마지막 값을 복제한다. 사전학습 없이 flatten head를 학습한다. X1 H1, X2 공통 평균 head에서 point와 patch 비교 H2, 두 자원 간 비선형 결합과 동일 규모 독립 대조 H3를 둔다. |
| iTransformer | 변수별 이력을 하나의 토큰으로 만들고 변수축 attention으로 변수 사이 연관을 학습한다. [원문](https://arxiv.org/abs/2310.06625) · [공식 구현](https://github.com/thuml/iTransformer) | 두 변수 토큰만 사용하는 직접 다중 horizon head다. X1 H1, X2 H3에서 같은 encoder의 대각 attention mask만 바꾼다. 마스크 조건은 Q/K가 구별해야 할 대안 토큰이 없어 유효 자유도가 감소한다. |
| TSMixer | attention 없이 시간 및 특성 축을 따라 MLP를 적용한다. [원문](https://arxiv.org/abs/2303.06053) · [공식 구현](https://github.com/google-research/google-research/tree/master/tsmixer) | PyTorch residual block과 시간·자원 공동 LayerNorm을 사용한다. X1 H1 및 X2에서 feature MLP 제거와 채널별 시간 정규화를 별도로 평가한다. H4는 완전한 mixer의 Transformer 대비 실제 오차 차이를 평가한다. |
| NLinear, DLinear | 선형 장기 예측 기준선으로 최근 수준 보정 또는 추세·잔차 분해를 사용한다. [원문](https://arxiv.org/abs/2205.13504) · [공식 구현](https://github.com/cure-lab/LTSF-Linear) | NLinear는 최종 관측을 빼고 예측에 복원한다. 같은 선형 head에서 이 연산만 제거하는 X2가 H5를 검증한다. 변화는 비율이 아닌 가산 차이다. DLinear는 이동평균과 잔차에 별개 선형층을 둔다. 고정된 24→6 범위에서 X3 H6의 비교 전문가다. |
| TCN | 팽창 인과 합성곱과 잔차 연결의 순차 모델을 순환 모델과 비교했다. [원문](https://arxiv.org/abs/1803.01271) · [공식 구현](https://github.com/locuslab/TCN) | 왼쪽 패딩, 두 합성곱과 dropout, 마지막 상태의 직접 예측 head를 사용한다. 국소 변화가 빈번한 구간에서 X3 H6를 평가한다. TCN의 순위로 patching 효과를 추론할 수는 없다. |
| LightGBM | 대규모 학습의 효율을 개선하는 트리 boosting을 제시했다. [원문](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [공식 구현](https://github.com/lightgbm-org/LightGBM) | 이력 24×2를 평탄화하고 horizon·자원별 CPU 회귀기 12개를 학습한다. A+는 head별 최적 round를 기록하며 X3에서 급증·간헐 사용의 H6 대조를 제공한다. |

RevIN은 분포 이동을 다루기 위해 입력 통계의 제거와 복원 및 학습 가능한 affine 변환을 제안했다. 이 프로젝트는 먼저 학습 날짜의 전역 통계로 표준화한다. X1의 ON은 각 입력 창·변수의 평균을 빼고 모집단 분산에 0.00001을 더한 뒤 제곱근으로 나눈다. 6개 출력에 같은 척도와 평균을 복원한 후, 전역 역변환과 용량 범위 clipping을 적용한다. 창 변환에는 학습 가능한 scale과 bias가 없다. 손실은 두 조건 모두 전역 표준화 단위 MSE다. [논문](https://openreview.net/forum?id=cGDAkQo1C0p) · [공식 구현](https://github.com/ts-kim/RevIN)

## 실험 전 확정한 판정 기준

오차 단위는 용량 분율이다. H1–H6은 데이터셋별로 판정한다. 3개 seed의 paired 차이를 먼저 평균하고 서버 단위로 재표집한다. 전체 가설 및 주 비교에 Holm 보정을 적용한다. 효과, 95% 구간, 보정 p값을 함께 보고한다. 신뢰구간과 보정 검정에서 반대 방향이 확인되면 기각, 증거 또는 표본이 부족하면 판단 보류로 기록한다. 탐색적 세부 비교는 가설을 승격하는 데 쓰지 않는다.

| 가설 | 주 비교 및 방향 |
|---|---|
| H1 | 5개 모델 평균에서 ON−OFF MAE가 음수이고, 입력 평균이 학습 평균에서 먼 상위 구간 및 창 변동성 상위 구간에서 각각 하위 구간보다 이득이 크다. |
| H2 | 같은 mean-pool head의 PatchTST에서 patch−point MAE가 음수다. flatten head의 비교는 보조 분석이다. |
| H3 | iTransformer에서 교차 변수 attention−대각 mask MAE가 음수다. PatchTST의 동일 규모 채널 대조와 TSMixer 결과가 어느 조건에서 일치하는지 함께 본다. |
| H4 | TSMixer−Vanilla Transformer MAE 차이의 상한이 0.001 미만이다. 분석 전에 정한 비열등성 한계는 용량 0.1%p이며 운영 비용으로 보정한 값은 아니다. |
| H5 | NLinear에서 마지막 관측값 차감·복원 ON−OFF MAE가 음수다. |
| H6 | 사전에 고정한 PatchTST와 LSTM 사이의 MAE 차이가 입력 변동성 상·하 구간에 따라 달라진다. 전문가별 승률·Oracle은 보조 지표다. 실제 Router·할당 비용 효과는 Phase C에서 별도로 검증한다. |

각 구간 최소 100개 창과 8개 서버를 요구한다. 3개 seed를 독립적인 서버 관측처럼 늘리지 않는다. Day 5는 기존 검증 및 정책 평가에 사용했고 Day 6도 이전 최종 평가에 사용했다. 이번 HPO는 Day 1–2 학습·Day 3 검증 후 Day 1–3 재학습으로 끝난다. Day 5 결과로 전문가를 다시 고르지 않는다. 동일 epoch·배치·표본은 조건 간 업데이트 수를 맞추지만 FLOP, 효과적인 용량, 최적 수렴 시점까지 맞추지는 않는다. 실측 전 H1–H6의 판정은 모두 보류한다.
