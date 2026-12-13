# v1.6 데이터와 연구 자산 복구

[첫 실행](../../README.md) · [외부 자산 목록](../../results/manifests/external.csv) · [발행 원본 대조표](../../results/manifests/publication.csv)

## 접근 범위

Phase 2A 독립 백업이 정본이다. 공개 다운로드 주소와 원자료 재배포 권한은 확인되지 않았다. 보관 담당자에게 사용 권한이 있는 사본을 요청한다. 원본 데이터와 체크포인트를 Git에 올리지 않는다. 비공개 원장에는 작업 식별자와 내부 경로가 있으므로 그대로 공유하지 않는다.

공개 목록 7,596행은 비공개 `handoff/external.csv`와 같은 자산 ID를 사용한다. `asset`을 백업의 `ASSETS.csv`에서 `자산 ID`로 찾아 `백업 위치`, `복원 상대 경로 또는 직접 경로`, `바이트`, `SHA256`을 확인한다. 원장 행에는 압축 파일과 그 내부 항목이 함께 들어가므로 용량을 단순 합산하지 않는다. `LOCAL`은 복원 파일, `SERVER`는 서버별 가중치 항목, `REMOTE`는 이미 백업한 원격 파일이다. 경로에 포함된 작업·서버 ID는 공개 목록에서 제외했다.

## Windows에서 복구

[설치 안내](environment.md)에 따라 분석 및 테스트 의존성과 Git을 준비한다. 원본과 분리한 짧은 경로에 8GB 이상의 여유 공간을 둔다. 아래 경로는 예시이며 출력과 보고서 폴더는 새 이름이어야 한다. Python 최적화 옵션 `-O`를 사용하지 않는다.

```powershell
$env:M1_BACKUP = 'C:\private\backup'
$env:M1_ASSETS = 'C:\private\restored'
Get-FileHash -LiteralPath "$env:M1_BACKUP\SHA256SUMS.csv" -Algorithm SHA256
python -B "$env:M1_BACKUP\restore.py" --out "$env:M1_ASSETS" --report "C:\private\check-01"
python -m forecasting verify
```

이 릴리스에 대응하는 해시 목록의 SHA-256은 `0681e8a06786665e780d698c53491443dbe5d89c7bd6abb72ab5f57542765355`다. 실행 전에 해시를 대조하고 신뢰할 수 있는 사본만 사용한다. 해시는 전자서명 기능을 제공하지 않는다. `restore.py`는 백업의 Git 코드도 실행한다. 종료 상태와 새 보고서의 `results.json`을 확인한다.

| 복구 위치 | 내용 |
|---|---|
| `M1_ASSETS/dataset`, `cache` | Alibaba·Borg의 Parquet 8개와 캐시 30개 |
| `M1_ASSETS/code`, `repo.git` | 발행 시점 소스 및 복구된 Git 이력 |
| `M1_ASSETS/A`, `study_results/plus`, `study_results/ax` | Phase A, A+ 및 A-X 기록과 상위 자산 |
| `M1_ASSETS/B/evaluation`, `B/published` | 평가 입력, 메타데이터, 원본 발행물 |
| `M1_BACKUP/predictions` | 예측 배열 172개. 원본을 직접 읽어 9.16GB 재복제를 피한다 |

[체크포인트 234개](../../results/manifests/checkpoints_index.json)는 `restore`를 `M1_ASSETS`에 붙여 찾는다. 추론 기본 선택은 이 중 `baseline_global` 20개다. 서버별 가중치 2,000개와 학습 재개 상태 1,099개는 별도 용도다. A4의 과거 ZIP만으로는 가중치가 복구되지 않는다. Phase 2A의 보완 파일과 검증 절차까지 함께 보관한다.

`verify`는 등록된 파일 크기와 SHA-256, 캐시 메타데이터, 두 도메인의 4개 분할을 확인한다. 보관본 전체의 파일 검증은 `restore.py`가 담당한다. 각 명령의 `--assets`, `bundle --backup`으로 환경변수를 대신할 수 있다.

## Parquet만 있을 때

`dataset/alibaba`와 `dataset/borg` 아래에 [등록 파일 목록](../../forecasting/data.py)의 8개 파일을 배치한다. 전처리는 새 캐시에만 쓴다. 기존 복원 캐시가 있는 경우 `prepare`는 생략한다.

```powershell
python -m forecasting prepare --assets C:\private\fresh --dataset-root C:\private\restored\dataset
python -m forecasting verify --assets C:\private\fresh --dataset-root C:\private\restored\dataset
```

`--dataset-root` 생략 시 `<assets>/dataset`을 사용한다. 새 캐시만 있으면 Persistence와 로컬 학습을 사용할 수 있다. 별도로 받은 가중치는 `--checkpoint`로 명시한다. 전처리 중단 시 기존 출력을 덮어쓰지 말고 다른 새 경로를 선택한다.

백업 캐시는 DuckDB 2.0.1로 작성했다. 문서 기본 버전 1.5.6으로 다시 만들면 두 도메인의 `task_index.parquet`는 작성기 정보와 파일 해시가 달라진다. Windows CPU 검증에서 두 인덱스의 스키마, 행 순서와 모든 값은 일치했고 나머지 28개 파일의 SHA-256도 일치했다. 30개 모두 동일한 바이트가 필요하면 백업 캐시를 복구한다. 별도 환경에서 DuckDB 2.0.1로 재생성해도 30개 해시가 일치했다.
