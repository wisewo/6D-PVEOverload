# v1.6 데이터 로더 (초기 구현)

원본 Parquet, audit, 파생 캐시는 Git으로 추적하지 않는다. 실습실 공용 저장소와 워커별 로컬 캐시를 사용한다. 아래는 로컬 테스트용 디렉터리 예시이며 `--input-dir`과 `--output-dir`은 실제 경로에 맞게 지정한다.

```text
6D-PVEOverload/
  data/
    alibaba/
      alibaba_task_window.parquet
      alibaba_task_meta.parquet
      alibaba_server_window_checked.parquet
      alibaba_server_audit_v15.parquet
    borg/
      borg_task_window.parquet
      borg_task_meta.parquet
      borg_server_window.parquet
      borg_server_audit.parquet
  data_pipeline.py
  prepare_data.py
  data_smoke.py
  tests/test_data_pipeline.py
```

기존 requirements.txt에 NumPy, DuckDB를 추가하거나 테스트 환경에서 별도로 설치한다.

```powershell
python -m pip install numpy duckdb
python -m unittest discover -s tests -v
python .\prepare_data.py --dataset alibaba --input-dir .\data\alibaba --output-dir .\data_cache\alibaba
python .\prepare_data.py --dataset borg --input-dir .\data\borg --output-dir .\data_cache\borg
python .\data_smoke.py --cache .\data_cache\alibaba
python .\data_smoke.py --cache .\data_cache\borg
```

`.gitignore`에 추가할 규칙:

```gitignore
/data/
/data_cache/
*.parquet
```

캐시에는 원본 수치 배열과 샘플 시작 인덱스, 서버 관측 마스크, 학습 구간 표준화 통계, 원본 파일 SHA256이 기록된다. 모든 데이터는 읽기 전용으로 사용하고 Model 1 입력/정답 변수는 호출자가 선택한다. Model 2 할당 정책은 아직 구현하지 않았다. 9개 합성 단위 테스트는 통과했지만 최종 v1.6 실제 Parquet 파일 전체로 실행하지는 않았다. 실제 실행 시 샘플 및 마스크 개수가 앞선 검증 로그와 일치하는지 검사한다.
