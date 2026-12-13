# 최종 결과 열람

[Model 1 최종 결과와 그림 8종](MODEL1_FINAL_RESULTS.md) · [실험 매트릭스 426행](tables/MODEL1_EXPERIMENT_MATRIX.csv) · [서버 단위 통계 검정 186행](tables/statistical_comparison.csv)

| 질문 | 표와 연구 기록 | 그림 |
|---|---|---|
| RQ1 단일·다변량 | [조건별 비교](tables/univariate_multivariate_comparison.csv) | [자원별 비교](figures/rq1_univariate_multivariate.png) |
| RQ2 서버별·전역 | [모델별 집계](tables/local_global_comparison.csv) | [서버별·전역](figures/rq2_local_vs_global.png) |
| RQ3 도메인 전이 | [교차](tables/cross_domain_comparison.csv) · [통합 학습](tables/pooled_learning_comparison.csv) | [교차·통합](figures/rq3_cross_and_pooled.png) |
| RQ4 최종 모델 | [성능과 비용](tables/model_comparison.csv) | [5종 비교](figures/rq4_model_comparison.png) |
| RQ5 입력 조건 | [이력 길이](tables/input_history_ablation.csv) · [추가 변수](tables/input_feature_ablation.csv) | [길이](figures/rq5_input_history.png) · [변수](figures/rq5_input_features.png) |
| RQ6 구조와 정규화 | [A-X 보고서](reused_ax/ABLATION_REPORT.md) · [구조](reused_ax/architecture_ablation.csv) · [정규화](reused_ax/normalization_ablation.csv) | [가설별 기록](reused_ax/HYPOTHESIS_RESULTS.md) |
| RQ7 워크로드 | [A-X 분석](reused_ax/WORKLOAD_ANALYSIS.md) · [OLS 구간별 결과](tables/mlr_workload_strata.csv) | [A-X 통계](reused_ax/statistical_comparison.csv) |
| B5 전달 특성 | [피크 분석](tables/peak_forecast_analysis.csv) | [과소예측](figures/b5_peak_underprediction.png) · [시점별 MAE](figures/b5_horizon_mae.png) |

## 원본과의 관계

[대조표](manifests/publication.csv)는 원본 manifest에 기록된 30개 파일과 그 manifest 자체를 포함한다. 이 중 24개는 원본 바이트를 유지했다. 최종 문서와 A-X 문서는 승인·등록 정보 생략 및 경로 안내를 반영했다. 수치와 통계 해석은 유지했다. 아래 JSON 3개는 공개 필드만 추출했다.

- [실험 manifest](manifests/experiment_manifest.json)는 실행 SHA, 프로토콜, 옵션 및 원본 해시를 담는다. `original_files`의 키는 기존 발행 폴더 기준이다.
- [체크포인트 인덱스](manifests/checkpoints_index.json)는 A+3에서 재사용한 18개와 B-M1의 216개를 연결한다.
- [전달 인덱스](manifests/m2_exports_index.json)는 Day 4 예측 22개와 메타데이터를 연결한다.

서버 식별자가 담긴 `local_global_per_server.csv`와 102,567,968바이트의 `reused_ax/workload_model_performance.csv`는 [비공개 보관본](../docs/guides/assets.md)에 있다. [외부 목록](manifests/external.csv)의 자산 ID로 원본을 찾는다. 데이터 재배포는 별도 권한 확인이 필요하다. [재현 안내](../experiments/README.md)를 따라 원래 경로 구조와 해시로 검증할 수 있다.
