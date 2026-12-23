# CAMUS 심장 초음파 분할과 박출률 추정

공식 환자 분할을 사용한다. 학습 400명, 검증 50명, 테스트 50명으로 구성되며 각 환자에서 2CH와 4CH의 ED·ES 네 프레임을 사용한다. 프레임을 자동으로 찾는 기능은 포함하지 않는다.

## 실험 결과

**웹 시연 모델 E6는 CAMUS 공식 테스트에서 좌심실 Dice 94.50%, 박출률 평균 절대오차 7.42%p를 기록했다.** 검증에서 비교한 63개 조합 중 E20은 평균 Dice가 가장 높았고, E6는 박출률 오차가 가장 작았다.

### CAMUS 앙상블 비교

검증과 테스트는 각각 50명, 200프레임이다. Dice는 원본 해상도에서 좌심실 내강(LV), 심근(MYO), 좌심방(LA)을 프레임별로 평가한 뒤 배경을 제외하고 세 구조에 같은 가중치를 주어 평균했다.

| 모델 | 검증 평균 Dice | 테스트 평균 Dice | 테스트 LV | 테스트 MYO | 테스트 LA |
|---|---:|---:|---:|---:|---:|
| E6 · C2 + C3 | 92.266% | 92.192% | 94.498% | 89.266% | **92.813%** |
| E20 · C1 + C2 + C3 + C4 | **92.365%** | **92.218%** | **94.578%** | **89.327%** | 92.749% |

| 모델 | 가중치 수 | 테스트 EF MAE | 테스트 EF RMSE | 네 프레임 추론 시간 |
|---|---:|---:|---:|---:|
| E6 | 10 | **7.42%p** | **9.03%p** | **124.8 ms** |
| E20 | 20 | 7.76%p | 9.48%p | 220.9 ms |

박출률(EF)은 두 단면의 예측 마스크로 Simpson 방식의 용적을 계산한 뒤 CAMUS 기록값과 비교했다. 추론 시간은 같은 환경에서 20회 측정한 평균이며 웹 표시와 리포트 생성 시간은 제외했다.

E20의 테스트 평균 Dice는 E6보다 0.026%p 높았다. 환자 단위로 짝지어 10,000회 부트스트랩한 차이의 95% 구간은 −0.049~+0.107%p로 우위가 뚜렷하지 않았다. 웹 시연에는 추론이 빠르고 EF 오차가 작았던 E6를 사용한다. 이전 실험에서도 같은 테스트 환자를 평가했으므로 모델 간 차이는 탐색적으로 해석한다.

<details>
<summary>단일 모델 6종의 검증 결과 보기</summary>

환자 분할을 고정하고 각 구조를 시드 0, 42, 123, 1234, 2024로 학습했다. 각 값은 독립적으로 평가한 다섯 번의 학습 결과에 대한 평균 ± 표본 표준편차다.

| ID | 구조 | 평균 Dice (%) | LV Dice (%) | EF MAE (%p) |
|---|---|---:|---:|---:|
| C0 | ResNet34 U-Net | 91.34 ± 0.15 | 93.93 ± 0.20 | 7.99 ± 0.59 |
| C1 | EfficientNet-B3 U-Net | 91.38 ± 0.15 | 93.98 ± 0.17 | 7.89 ± 0.63 |
| C2 | ConvNeXt-Tiny U-Net | 91.38 ± 0.18 | 94.04 ± 0.13 | 7.84 ± 0.44 |
| C3 | SegFormer MiT-B2 | 91.41 ± 0.30 | 94.01 ± 0.16 | 8.23 ± 1.24 |
| C4 | ResNet34 U-Net + Deep Supervision | 91.45 ± 0.14 | 94.01 ± 0.22 | 8.34 ± 0.22 |
| C5 | ResNet34 Attention U-Net | 91.41 ± 0.09 | 94.01 ± 0.04 | 7.79 ± 0.71 |

</details>

### 외부 데이터 일반화 평가

E6 가중치를 고정하고 추가 학습 없이 **4CH**만 비교했다. 괄호는 해당 구조의 정답이 있는 평가 프레임 수다.

| 데이터셋 | LV Dice | LA Dice |
|---|---:|---:|
| CAMUS 공식 테스트 | 95.24% (100) | 93.55% (100) |
| [Unity](https://data.unityimaging.net/) 공개 검증 자료 | 83.63% (238) | 85.64% (120) |
| [CardiacUDC](https://huggingface.co/datasets/MedOtter/CardiacUDC) 원본 면적 마스크 | 64.24% (1,548) | 65.18% (1,519) |
| CardiacUDC 사후 면적 점검 | 70.34% (1,411) | 70.17% (1,411) |

Unity는 전문가가 표시한 윤곽을 마스크로 복원했다. CardiacUDC에서는 일부 정답이 수십 픽셀에 불과해 LV와 LA가 각각 100픽셀 이상인 프레임을 별도로 집계했다. 두 CardiacUDC 행의 차이는 평가 대상이 달라진 결과다. 외부 자료에서는 두 단면을 이용한 EF 정확도를 검증하지 않았다.

같은 4CH 프레임에서 화면 중앙의 가로·세로 80%를 확대하는 추가 실험을 했다. CardiacUDC 사후 점검 집합의 LV Dice는 70.34%에서 73.59%로 올랐지만 Unity는 83.63%에서 83.64%, CAMUS는 95.24%에서 94.94%로 변했다. 이 전처리는 웹 시연에 적용하지 않았다.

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
