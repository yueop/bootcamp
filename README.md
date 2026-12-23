# CAMUS 심장 초음파 분할과 박출률 추정

공식 환자 분할을 사용한다. 학습 400명, 검증 50명, 테스트 50명으로 구성되며 각 환자에서 2CH와 4CH의 ED·ES 네 프레임을 사용한다. 프레임을 자동으로 찾는 기능은 포함하지 않는다.

## 환경 준비

Ubuntu 24.04 / WSL2, Python 3.12, NVIDIA CUDA 환경에서 저장소 최상위로 이동해 실행한다. requirements.txt는 데스크탑에서 사용한 주요 패키지 버전이다. GPU 및 팀원별 환경에 따라 재학습 수치는 달라질 수 있다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available()"
```

CAMUS 데이터는 사용 조건에 따라 별도로 준비한다. config.yaml의 root 하위에 다음 구조를 유지한다. 원본 NIfTI, GT, 간격 정보 및 EF가 기록된 cfg가 필요하다.

```text
data/CAMUS_public/
  database_nifti/patientXXXX/
    patientXXXX_2CH_ED.nii.gz
    patientXXXX_2CH_ED_gt.nii.gz
    ... 나머지 방향과 시점도 동일
    Info_2CH.cfg
    Info_4CH.cfg
  database_split/
    subgroup_training.txt
    subgroup_validation.txt
    subgroup_testing.txt
```

## 최종 실험 재현

기존 가중치가 있으면 학습을 건너뛴다. 각 파일의 경로는 `runs/c_final/<모델>/<시드>/best.pth`이다. 여기에 없으면 `runs/ensemble_team/weights/<모델>/<시드>/best.pth`를 확인한다. 데이터와 가중치는 Git에 포함하지 않는다. 동일한 예측을 비교하려면 해당 실험에서 저장한 가중치를 사용한다.

| 실행 이름 | 필요한 모델 | 가중치 수 |
|---|---|---:|
| E6 (웹 시연) | C2, C3 | 10 |
| E20 (검증 평균 Dice 1위) | C1, C2, C3, C4 | 20 |
| search (검증 63개 조합) | C0부터 C5까지 | 30 |

처음 학습할 때는 사전학습 인코더 다운로드가 필요할 수 있다. 전체 학습 예시는 아래와 같다. E20만 재현하려면 첫 줄에 C1 C2 C3 C4만 둔다. 기존 출력 디렉터리는 미리 별도로 보관한다.

```bash
for tag in C0 C1 C2 C3 C4 C5; do
  for seed in 0 42 123 1234 2024; do
    python -m repro.train_member "$tag" "$seed" || exit 1
  done
done
```

최종 실험 진입점은 repro/train_member.py다. 384×384, 마스크 nearest-exact, 4클래스, 배치 8, AdamW, 초기 학습률 0.001, 최대 30에폭, patience 7을 사용한다. 학습 시 Poor 영상도 블러 증강 대상이다. 기본 train.py 실행과 조건이 다르다.

검증에서만 조합을 선택한다. 테스트는 고정한 모델로 실행한다. E6는 이전에도 같은 테스트 환자로 평가했으므로 비교 결과는 탐색적으로 해석한다.

```bash
python -m repro.evaluate search
python -m repro.evaluate E20 --split testing
python -m repro.evaluate E6 --split testing
```

출력 경로는 `runs/reproduced/<실행 이름>/<validation 또는 testing>/`이다. 같은 경로를 덮어쓰지 않는다. 고정 모델은 각 모델의 softmax 확률을 평균한 후 원본 해상도로 보간하고 argmax를 적용한다.

- scores.csv에 배경을 제외한 LV, MYO, LA의 프레임별 Dice 평균과 EF 오차(%p)를 기록한다. Dice는 0~1 단위다.
- 모델별 CSV에는 프레임별 Dice, *_ef.csv에는 환자별 참조 EF와 Simpson 계산 결과가 들어간다.
- 고정 모델 실행 시 by_view.csv와 프레임별 NPZ도 저장한다. mask는 0 배경, 1 LV, 2 MYO, 3 LA이며 spacing은 x, y 순서다.

## 웹 시연

E6 테스트 결과를 준비한 뒤 실행한다. 새 영상 추론에는 E6 가중치도 필요하다. 선택 기능인 한 줄 요약은 로컬 Ollama에서 `ollama pull qwen3:1.7b`로 모델을 준비한 후 사용한다. 연구용 시연이며 임상 판독을 제공하지 않는다.

```bash
python -m streamlit run repro/demo.py --server.address 127.0.0.1 --server.port 8503
```

## 버전 관리

루트의 새 파일은 기본적으로 제외한다. 새 의존 소스가 생기면 .gitignore 허용 목록에 추가한다. repro 아래 Python 소스는 자동으로 포함된다. 커밋 전에 `git diff --cached --stat`으로 대상 파일을 확인한다.
