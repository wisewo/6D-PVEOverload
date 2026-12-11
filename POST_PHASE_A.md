# Phase A 이후 실험 계획

A+ 추가 HPO, A-X 설명 실험 및 A+ 체크포인트 기반 B·C 승인 경로는 [별도 실행 계획](PHASE_PLUS_AX.md)에 기술한다. 아래 표는 기존 A4 기반 계획의 작업 수다.

후속 Controller는 개인 PC에서 실행하고 학습, 추론, Oracle, Router, Allocation은 모두 ClearML의 `lab-poc` Worker에서 실행한다. Phase A의 입력은 커밋 `97c2c61032050418bdbaee0d0273adeb33df7d17`과 설정 해시 `bfedaedd5db882bcf41e293e1bc0351d52743d588453e93b0c0081cdb6c232a7`의 기존 결과 디렉터리다.

## 계획 검토 및 한 번의 승인

- `python post_run.py dry-run --graph`는 ClearML에 연결하지 않고 전체 노드, 의존성, CPU/GPU 배치와 승인 해시를 JSON으로 출력한다. `--graph`를 생략하면 작업 수만 확인할 수 있다. `plan`은 승인 대상 설정과 커밋을 출력한다.
- `python post_run.py review --phase-a "<Phase A 실행 디렉터리>"`는 완료된 A2·A3의 Day 3 근거를 읽는다. 기본 계획은 LSTM, 3개 seed, 전문가 11개, 데이터셋별 첫 적격 서버를 사용한다. 추가 HPO 기본값은 꺼짐이다.
- Phase A 완료 후 `python post_run.py run --phase-a "<Phase A 실행 디렉터리>" --approved-plan "<확정한 해시>"` 한 번으로 시작한다. 실행기는 360개 Task의 승격 경로와 체크섬, A4 백업, 승인된 커밋과 계획, 원격 브랜치, Dataset과 Queue를 확인한다. 승인은 후속 worktree의 `post_results/<해시>/approval.json`에 저장한다.
- Controller 재시작 시 `python post_run.py resume`으로 같은 승인을 재사용한다. 별도 계획 파일을 사용했다면 동일한 `--plan`을 지정한다. 계획이나 코드가 바뀌면 다른 실행 디렉터리와 승인 해시가 생성된다.
- 단위 테스트와 비상 실행용 `local`은 기존 순차 경로를 사용한다. `run`과 같은 Phase A 검증과 승인을 거치며 결과는 `post_results/<해시>/local/`에 저장한다. 로컬 의존성은 `requirements_post.txt`에 있다.

## 기본 계획의 분산 작업

| 작업 | CPU | GPU | 선행 산출물 |
|---|---:|---:|---|
| 동일 표본 기준선 평가 | 8 | 0 | Phase A cohort 감사 정보 |
| A4 Day 5 평가 | 6 | 48 | 해당 A4 모델 |
| Phase B 학습 | 0 | 51 | A4 확정 설정 |
| Phase B 평가 | 0 | 72 | 해당 B 체크포인트 또는 Global A4 모델 |
| Phase C 전문가 추론 | 20 | 96 | 해당 전문가의 A4 모델 또는 기준선 |
| Day 4 Router 및 Allocation 학습 | 12 | 0 | 해당 데이터셋·seed의 Day 4 예측 |
| Day 5 정책 및 Oracle 평가 | 12 | 0 | 해당 정책 모델과 Day 5 예측 |
| **합계** | **58** | **267** | **325개** |

초기에 247개가 실행 가능하다. Controller는 온라인 Worker 수와 계획 상한 18 중 작은 수만큼 제출한다. 각 데이터셋·seed에서 Day 4 예측만 준비되면 정책을 학습하고, 정책별 Day 5 자료가 준비되는 대로 평가한다. 두 기준선의 결정 시점 예측은 같은 데이터셋·날짜의 모든 seed가 공유한다. B에서 서버 선택을 `all`로 바꾸면 Worker가 Day 1–3에서 서버 목록을 확인한 후 해당 데이터셋의 노드를 추가한다. 추가 HPO를 활성화하면 A3 진단 결과에 따라 후보 작업이 추가된다.

## 산출물 전달 및 복구

Worker는 검증된 v1.6 Dataset 캐시를 재사용하고 A4 체크포인트를 원본 ClearML Task의 `forecast`에서 받는다. B 체크포인트, C 예측 배열과 정책 모델도 생산 Task에서 소비 Worker로 직접 전달한다. Controller는 작은 결과 JSON, 최종 모델 백업, Task ID와 체크섬을 수집한다. 대용량 중간 예측 배열은 ClearML에 보관하고 Worker가 읽을 때 파일 바이트의 SHA-256을 검사한다.

`progress.md`와 `progress.json`은 폴링 주기마다 갱신된다. 현재 및 직전 상태 파일, 제출 전 기록한 논리 작업명과 시도 번호, 프로젝트별 정확한 이름 조회가 재시작 시 중복 제출을 막는다. 의존성·체크섬 오류는 후속 제출을 차단한다. 일시적인 Worker 오류에는 최대 두 번의 재시도를 허용한다. 신경망은 완료한 epoch, LightGBM은 출력 head, 정책은 완료한 booster에서 복구한다. 평가·추론은 실패한 노드만 다시 실행한다.

기준선·A4·B·C·선택 HPO 각각의 결과가 모두 검증되면 `backups/`에 해당 ZIP과 상태 사본을 보관한다. 단계 백업 완료 여부는 다른 단계 제출의 선행 조건이 아니다. 최종 보고서와 체크섬은 `published/`에 저장하고 전체 결과는 `backup.zip`으로 보관한다.

## HPO 진단

- 모델·데이터셋별 A2의 12개 후보와 A3로 승격된 두 후보의 순위를 표시한다. A3 순위는 두 seed의 평균이다. 모델 간 순위도 데이터셋·단계별로 산출한다. A2와 A3는 표본 크기가 달라 순위 변화 하나로 표본 크기의 인과 효과를 추정할 수 없다.
- A3에서 후보 순위 역전, seed 간 승자 불일치, 상한에서의 최적점이나 마지막까지 개선되는 검증 곡선이 관찰되면 추가 탐색 검토를 표시한다. 신경망의 실제 종료 epoch, 최적점의 상한 도달 여부, 정규화 학습 MSE와 Day 3 MAE를 함께 제공한다.
- LightGBM의 기존 로그는 12개 출력별 최적 round와 MAE를 제공한다. 종료 round와 매 round의 손실은 미기록이다. head별 상한 도달 수와 최적 round 분포를 제공한다.
- 기본 후속 계획은 후보 예산만 제안한다. 계획 확정 시 `run_paired_probe`를 켜면 표시된 그룹의 A3 두 후보·두 seed에 대해 Day 1–2 고정 262,144개, Day 3 고정 65,536개로 예산을 짝지어 비교한다. 신경망은 patience 5로 기존 상한과 30 epochs, 트리는 patience 8로 64와 128 rounds를 비교한다. 확장 예산 MAE에서 기준 예산 MAE를 뺀 값이 음수이면 확장 쪽이 개선된 것이다. 이 비교는 기존 A4 승자와 독립된 후속 결과다.

## 예측과 비용

Persistence와 Moving Average(창 24)는 A1/A2/A3의 Day 3 검증 시작 행 해시를 대조한 뒤 같은 창에서 재평가한다. A4 54개 체크포인트와 두 기준 모델은 Day 5 전체의 동일한 24→6 적격 창에서 평가한다. 물리 단위 CPU·메모리 MAE/RMSE와 각 horizon의 오차를 기록한다. seed 집계는 동일 cohort 안의 산술 평균과 표본 표준편차(ddof=1)다. 한 번만 평가하는 기준 모델에는 표준편차가 없다.

Phase B는 Day 1–3에만 학습한다. A4 학습 설정과 고정 길이를 재사용하며 단변량 CPU·메모리, 공동 예측, 데이터셋 통합, 양방향 cross-domain, 서버별 local/global, 이력 길이와 최대값 입력 추가를 비교한다. 기본 입력 ablation은 CPU 최대값만 추가, 메모리 최대값만 추가, 두 최대값 추가의 세 조건이다. 계획의 입력 목록으로 직접 예측 head의 목표 자원까지 입력에서 제외할 수 있다. TSMixer/iTransformer는 예측 대상 토큰에 해당하는 입력을 요구한다. DLinear/NLinear/PatchTST는 이 구현에서 목표 채널만 사용하므로 보조 변수 실험에서 제외한다. 짧은 이력이 선택된 DLinear kernel보다 작으면 가능한 홀수 폭으로 줄여 체크포인트에 기록한다.

통합 모델은 계획에서 지정한 참조 도메인의 A4 설정과 양쪽 학습 행의 가중 통계를 쓴다. Cross-domain은 출발 도메인의 A4 체크포인트와 정규화를 그대로 사용한다. Local/Global은 동일 서버·동일 시점에 대해 비교한다. 기본 서버는 학습 구간에 적격 창이 있는 정렬된 첫 ID다. `local_servers`에는 `all`, ID 목록 또는 데이터셋별 목록도 지정할 수 있다. Phase B는 모든 길이가 평가 가능한 공통 예측 시작점을 사용한다. 따라서 Phase B와 A4의 표본 수는 다를 수 있다.

신규 학습은 경과 시간과 PyTorch 최대 할당 GPU 바이트를 기록한다. 추론 시간은 배치별 전송·모델 호출·결과의 CPU 반환까지 동기화해 측정한다. 데이터 읽기와 metric 계산은 추론 타이머 밖에 있다. CPU의 GPU 항목과 기존 A4의 과거 학습 시간·최대 메모리는 빈 값으로 둔다. 신경망은 가중치 수, 트리는 학습한 leaf 값 수를 제공한다.

## Oracle·Router·Allocation과 출력

Phase C는 같은 seed·데이터셋의 두 기준 모델과 A4 전문가를 기존 결정 cohort 순서에 맞춘다. Day 4에서 rule, 분류·회귀 Router와 expert×margin 할당 비용 모델을 학습하고 Day 5에서 고정 정책을 평가한다. 입력은 결정 전의 이력과 관측 용량이다. Oracle은 6개 정답을 모두 관측한 코호트에서 계산한 사후 예측 상한으로만 보고한다. 할당 평가는 기존 capacity projection과 관측 마스크를 사용해 shortage, waste, future overbook, 비용 4:1·9:1을 집계한다. Day 6은 이전에 사용한 테스트이며 이번 후속 계획의 평가 범위는 Day 5까지다.

완료된 `published/`에는 trial·seed·라우팅·할당·HPO CSV, 전체 JSON, Markdown, PNG가 있다. `units/`에는 체크포인트, Router 모델, cohort 근거와 복구 영수증이 남는다. `backup.zip`은 이 두 디렉터리를 보관하고 CRC를 확인한다.
