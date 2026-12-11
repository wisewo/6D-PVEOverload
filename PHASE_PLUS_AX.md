# Phase A 이후의 추가 HPO와 설명 실험

실행 단위는 고정한 Git 커밋, v1.6 Dataset ID, 구성 해시와 원본 체크포인트 SHA-256이다. 기존 Phase A의 360개 작업, 승격 계보와 A4 백업을 원본 디렉터리에서 읽어 검증한다. 별도 worktree의 `study_results/`에만 기록한다. 연구 가설, 모델 선정 근거, 효과의 방향과 판정 기준은 [실험 전 문서](MODEL_SELECTION_RATIONALE.md)에 있다.

| 단계 | 자료와 작업 |
|---|---|
| A+ Smoke | Alibaba의 GPU LSTM과 Borg의 CPU LightGBM을 실제 lab-poc에서 작은 표본으로 학습·재로딩·검증한다. |
| A+1 | 9개 모델 × 2개 데이터셋 × 12개 기존 후보. Day 1–2 고정 262,144개 학습 창, Day 3 고정 65,536개 검증 창. 최대 30 epoch·patience 5 또는 512 rounds·patience 15. |
| A+2 | 도메인·모델별 A+1 상위 2개와 기존 A3 승자의 합집합. 같은 확대 예산으로 전체 Day 1–2 학습, Day 3 검증, 2개 seed. 후보 ID로 동률을 해소한다. |
| A+3 | 두 seed에서 CPU·메모리와 6개 horizon을 동일 가중한 MAE 평균으로 선정한다. 최적 epoch 또는 head별 round 중앙값을 반올림한다. A4와 설정 및 길이가 같으면 검증한 기존 가중치를 사용한다. 바뀐 그룹만 Day 1–3 전체와 3개 seed로 재학습한다. |
| A-X | A+ 완료 manifest 54개를 다시 승격 기록과 대조한 뒤 실제 GPU에서 변형별 forward/backward Smoke를 수행한다. X1은 60조건이다. X2와 X3가 같은 조건의 학습 및 예측을 공유한다. |
| B·C | A-X 종료 시 A+ manifest, 학습 적격 서버 목록, 승인 해시와 정확한 작업 수를 발행한다. B·C 제출은 별도 승인 해시를 받는 진입점에서만 수행한다. |

A+ 학습은 288–378건이며 CPU Day 3 기준선 작업 4건과 Smoke 2건이 별도로 있다. X 단계는 신규 학습 90개, 예측 148개, 특성 계산 2개, seed별 분석 6개, 데이터셋별 통계 2개와 별도 GPU Smoke 1개로 구성한다. 두 기준선의 예측은 세 seed에서 공유한다. 모든 신경망 학습·추론은 GPU, LightGBM·비학습 기준선·워크로드 계산과 서버 bootstrap은 CPU Worker가 맡는다. 개인 PC는 검증, 소규모 표 취합, 그림, 보고서 및 백업을 담당한다.

## 평가와 재현

Day 5의 24→6 적격 창 시작 행을 배포 Dataset의 samples_val 인덱스와 일치시킨다. 예측별 서명에는 dataset, 순서화된 시작 행 SHA-256, 날짜와 개수가 들어간다. X1과 X2는 확정된 A+의 전역 통계, 표본 해시, 배치·순서, optimizer·학습률·MSE, 고정 학습 길이를 재사용한다. ON/OFF와 구조 대조는 각 모델 안에서 짝지으며, 모델 간 H4 비교에는 튜닝된 예산도 함께 영향을 준다. 서버 단위 재표집 4,999회에 모든 창과 seed의 대응을 보존한다. 주 가설 검정과 탐색 비교는 각각 두 도메인에 걸쳐 Holm 보정한다. 신뢰구간은 개별 비교의 percentile 95% 구간이다. 절대 MAE의 0.001 비열등성 한계는 H4의 사전 분석 결정이다.

입력 수준·분산·추세·급증과 CPU/메모리 선행·후행 상관은 각 예측 전 24개 값으로 계산한다. 경계는 Day 1–3에서 고정한 최대 65,536개 이력창의 삼분위수다. 급증은 학습 이력 절대 증분의 95% 분위수를 넘는 양의 증분이다. Task 수준 요약은 Day 1–3에 실제 관측된 행으로 산출하고 Task를 동일 가중해 별도 경계를 맞춘다. 미관측 Task의 학습 통계는 미정 구간에 둔다. 자원별 영값 비율, 양수 사용 비율, 0↔양수 전환 빈도를 구분한다. 두 자원이 모두 24시점 내내 0이면 비활성형이다. 전환이 실제로 관측되고 전환 빈도가 학습 상위 구간일 때 간헐형으로 분류한다. 상수 창의 자기상관도 미정이다. 반복형은 짧은 창 안의 지연 상관에 대한 운영상 정의다. 실제 주기나 원인, 장기 지속성을 입증하지 않는다.

micro 오차는 창·horizon·자원에 동일 가중치를 둔다. Task 또는 서버 macro RMSE는 해당 단위 안에서 제곱근을 취한 뒤 단위별 동일 가중치로 평균한다. 최적 빈도는 기본 전문가 11개 중 창별 평균 절대 오차 최솟값의 빈도이며 동률은 나눈다. Oracle은 같은 창의 사후 최솟값이다. 정책 결정 cohort에는 관측 마스크 등 별도 요건이 있어 C의 Day 4·5 추론은 그 결정 순서로 수행한다.

## 실행과 복구

`study_controller.py dry-run`은 제출 없이 규모를 보여준다. `study_controller.py all --phase-a <원본 실행 폴더>`는 원본 검증부터 보고서까지 연결한다. `plus`와 `ax` 진입점을 개별 프로세스로 실행해도 동일한 승격 장벽을 적용한다. `ax`는 manifest를 기다리며 B·C 제출 기능을 호출하지 않는다. 기존 Controller의 lock, 정확한 Task 이름 조회, 시도 번호, epoch/head 복구, 환경 검증 및 단계 ZIP을 사용한다. 일시적 오류는 기존 재시도 규약을 따른다. 모델 무결성 또는 누출 검사가 실패하면 후속 제출을 중지한다.

- `study_results/plus/<단계>/progress.json`, `state.json`, `units/`, `backups/`에 실제 작업 ID, 체크섬, 검증 결과와 백업이 있다.
- `study_results/plus/checkpoint_manifest.json`에는 각 데이터셋·모델·seed의 최종 출처, 학습 범위, 설정, 길이, 가중치 해시와 전역 통계가 있다.
- `study_results/ax/published/`에 요청한 Markdown, CSV, figures, experiment_manifest.json 및 phase_bc_plan.json이 생성된다. `study_results/ax/backup.zip`에 최종 보고와 단계별 백업을 보관한다. 대형 원시 예측은 ClearML에 보관하고 산출물 참조와 SHA-256을 백업에 포함한다.
- B·C 승인 후 `bc_from_plus.py --approved-plan <발행된 해시>`는 이 승인을 원자적으로 저장하고 확정된 모델로 기존 Worker 경로를 사용한다. LSTM·TSMixer의 local/global 비교는 학습 적격 서버를 8개씩 묶고 checkpoint에 완료 서버와 현재 epoch를 보존한다. 균형 통합 학습은 Alibaba global과 같은 총 창 수를 두 도메인에 분할하며 전역 통계는 기존 pooled 조건과 일치시킨다.
