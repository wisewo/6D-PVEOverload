# 실행 환경과 검증

저장소 루트가 Python 모듈 검색 경로가 되도록 루트에서 `python -m forecasting`을 실행한다. 데이터·코드·설정 파일의 상대 위치를 유지한다. 패키지 인덱스 접근이 가능한 환경에서 새 가상환경을 만들고 목적에 맞는 파일을 설치한다.

| 목적 | 설치 명령 |
|---|---|
| 기본 실행 | `python -m pip install -r requirements.txt` |
| 기존 CUDA 학습 환경 | `python -m pip install -r configs/gpu.txt` |
| 오프라인 재발행 | `python -m pip install -r configs/analysis.txt` |
| 테스트 | `python -m pip install -r configs/test.txt` |
| 백업 복구와 검증 | `python -m pip install -r configs/analysis.txt -r configs/test.txt` |
| 과거 분산 연구용 추가 도구 | `python -m pip install -r configs/research.txt` |

일반 실행은 NumPy, DuckDB, PyTorch를 사용한다. GPU 파일은 PyTorch의 cu128 빌드를 지정한다. 분석에는 SciPy, Matplotlib과 보존된 코드의 YAML 및 잠금 모듈이 필요하다. 분산 연구에서는 ClearML과 과거 LightGBM 후보도 필요하다. 원래 커밋에서 분산 실행 시 해당 커밋 자체의 의존성 파일과 승인 절차를 사용한다.

## 버전의 근거와 한계

- `requirements_v2.txt`의 핀을 따랐다. 복원된 A+3 실행 기록 51개에서 NumPy 2.4.6, DuckDB 1.5.6, PyTorch 2.8.0+cu128, SciPy 1.17.1, filelock 3.32.7, PyYAML 6.0.4, LightGBM 4.6.0, ClearML 2.3.0을 확인했다. `requirements_post.txt`의 Matplotlib 범위는 `>=3.8,<4`다. 과거 v1의 느슨한 범위는 [원래 이력](../history/README.md)에 남아 있다.
- PyTorch 2.8.0용 휠과 나머지 패키지를 함께 설치할 수 있는 64비트 Python 환경을 선택한다. Python 3.12를 첫 후보로 권장한다. 검증 PC의 Python 3.14에 원격 학습용 핀이 설치된다고 가정하지 않는다. 원격 실행의 정확한 Python 패치 및 모든 OS 빌드는 확인되지 않았다.
- Windows 검증 PC의 기존 환경은 Python 3.14.6, NumPy 2.5.2, DuckDB 2.0.1, PyTorch 2.14.1+cu126, SciPy 1.18.1, Matplotlib 3.11.2, PyYAML 6.0.3, filelock 3.32.3, LightGBM 4.6.0, Pillow 12.3.0, pytest 9.2.0이었다. CPU에서 복구·비교했다. 테스트 도구는 검증 PC 버전을 사용한다. 이 환경은 기존 복구본 검증에 사용했다.
- Windows x64의 새 Python 3.12.16 가상환경에서 위 기본·분석·테스트 의존성을 설치했다. PyTorch 2.8.0 CPU로 일반 실행, 복구, 실제 자산 테스트 및 오프라인 재발행을 확인했다. GPU 학습과 Linux·macOS 동작은 검증하지 않았다.
- CUDA 12.8용 빌드에는 호환 NVIDIA 장치 및 드라이버가 필요하다. OLS 학습은 CPU를 사용한다. CUDA 사용 전 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`로 확인한다. 기존 CMD 실행 도구는 Windows 전용이다.

## 테스트

```powershell
python -m pytest -q
```

기본 검사는 합성 데이터로 수행한다. [백업 복구](assets.md) 후 두 환경변수를 설정하고 실제 자산까지 검사하려면 다음을 실행한다. 백업에서 복원한 코드가 실행되므로 신뢰하는 원본만 사용한다.

```powershell
$env:M1_PARITY = '1'
python -m pytest -q -s
```

원본과 정제 코드의 CPU 출력을 동일 입력으로 비교한다. 복원 예측과의 비교에는 Phase 2A의 `rtol=1e-4`, `atol=1e-5`를 사용한다. 234개 가중치와 두 도메인의 Day 4·5 예측에 대해 파일 해시와 대표 입력을 확인한다. 전 표본의 수치 재계산은 수행하지 않는다. `M1_PARITY`를 해제하면 외부 자산 전용 테스트는 건너뛴다.
