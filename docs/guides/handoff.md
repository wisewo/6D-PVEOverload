# Model 2에 예측 전달하기

[자산 복구](assets.md) · [Day 4 인덱스](../../results/manifests/m2_exports_index.json) · [전달 모듈](../../forecasting/m2_interface.py)

두 도메인에 각각 Persistence 1개, OLS 1개, 신경망 3종 × 3개 seed가 있다. 기존 22개 번들은 `M1_BACKUP`의 원본 배열과 `M1_ASSETS`의 캐시·메타데이터를 함께 읽는다.

```powershell
python -m forecasting bundle --dataset borg --model lstm
```

새 번들이 필요하면 비어 있는 새 경로 이름을 사용한다. `export`는 Day 4 전체를 처리하므로 기존 번들 조회에는 실행할 필요가 없다. 기본은 복원된 전역 가중치다. 직접 학습한 가중치는 `--checkpoint`와 맞는 `--model`, `--dataset`, 신경망 `--seed`를 지정한다. 최종 전달에는 전체 학습이 확인된 모델만 사용한다.

```powershell
python -m forecasting export --dataset alibaba --model persistence --out runs/day4
python -m forecasting bundle --dataset alibaba --model persistence --folder runs/day4
```

`predictions.npy`는 little-endian float32 `[N,6,2]`, `m2_meta.json`은 `model2-handoff-v1`이다. 두 파일과 같은 v1.6 캐시를 사용한다. 전달 전에 배열 SHA-256, 예측 시작 행을 little-endian int64로 인코딩한 코호트 해시, 표본 수와 분할을 검사한다. 공식 번들은 추가로 원본 메타데이터 해시를 확인한다. 기존 메타데이터의 내부 계보는 비공개로 유지한다.

```python
import os
from pathlib import Path
from forecasting.inference import day4, select

assets = Path(os.environ["M1_ASSETS"])
job = select("borg", "lstm", 20261209)
bundle = day4(assets / "cache" / "borg", job,
              assets=assets, backup=Path(os.environ["M1_BACKUP"]))
batch = bundle.get([0, len(bundle) // 2, len(bundle) - 1])
assert batch["forecast_6"].shape == (3, 6, 2)
```

| 필수 필드 | 의미 |
|---|---|
| `dataset`, `server_id`, `workload_id` | 도메인과 배치별 서버·워크로드 식별자 |
| `decision_timestamp` | 예측 첫 창의 5분 단위 인덱스 |
| `past_history` | 과거 관측 `[N,24,2]` |
| `forecast_6` | 의사결정 시점의 예측 `[N,6,2]` |
| `future_truth`, `valid_mask` | 사후 정답 `[N,6,2]`과 실제 관측 여부 `[N,6]` |
| `model_name`, `seed`, `split` | 모델, 결정론적 모델이면 null인 seed, 분할명과 일자 |

`lineage`는 추가 필드다. 미래 정답은 평가용으로만 사용한다. 학습용 예측은 Day 4 `m2_train`으로 한정한다. 저수준 API는 과거 검증을 위해 `val`과 `test`도 지원하며 `m1_train`은 거절한다. 데이터와 결과를 전달하는 모듈만 포함한다. 팀의 Model 2 학습이나 정책 실행은 별도로 관리한다.
