# Unity-AI-NPC-System

[English](README.md) | 한국어

사람의 플레이 로그를 모방 학습(MLP)한 Unity 검술 대전 NPC를 만들고, 기준선들과 통제된 대전으로 비교한 프로젝트입니다.

## 한눈에 보기

- **만든 것:** 플레이 로그 수집(10 Hz) → 학습 → ONNX → 게임 안 실시간 추론 → 자동 대전 평가
- **확인한 것:** 행동 비율을 맞추는 것만으로는 상대에게 반응하지 않았습니다. 학습한 NPC는 사람보다 훨씬 약했습니다.
- **남은 것:** 참여자 1명의 데이터이고, 사람이 느끼는 "닮음"과 재미는 아직 평가하지 않았습니다.

| 환경 | 버전 |
|---|---|
| Unity | 6.3 LTS (6000.3.26f1), Unity Sentis 2.6.1 (`com.unity.ai.inference`) |
| 학습 | PyTorch 2.8.0, ONNX opset 15 |

## 구조

<img width="600" alt="System Architecture" src="docs/System%20Architecture.png" />

<img width="341" alt="AI Decision Flow" src="https://github.com/user-attachments/assets/b88dd3e7-46bd-4d79-ab32-ced183b9e19b" />

| 역할 | 위치 |
|---|---|
| 플레이 로그 수집 (19개 입력, 10개 행동) | `CombatDataLogger` |
| 학습 (결정 시점 표본, 로그 파일 단위 교차검증) | `Tools/train.py` |
| 게임 안 추론 (CPU, softmax 표본 추출, 결정당 약 0.09 ms) | `MLBrain` |
| 자동 대전 | `MatchRunner` |
| 분석 | `Tools/analyze_conditional.py`, `Tools/time_metrics.py`, `Tools/robustness_checks.py` |

## 문제와 해결 과정

| 발견한 문제 | 원인 | 고친 것 |
|---|---|---|
| 학습한 모델이 NPC 행동에 연결되지 않음 (초기 버전) | 추론 입력이 채워지지 않았고 출력은 로그로만 남음 | 추론 결과가 행동으로 실행되도록 다시 구성 |
| 테스트 정확도 93.47% (철회) | 한 번의 무작위 분할, 입력에 현재 행동이 섞임 | 로그 파일 단위 교차검증, 결정 시점 표본 |
| 학습 NPC가 소극적 | 이동 상태 갱신, 에이전트 회피 거리, 행동 선택 방식 | 세 가지 수정 |
| 타격 규칙이 캐릭터마다 다름 | NPC의 큰 트리거 구체까지 타격으로 처리 | 모두 "검이 몸에 닿을 때"로 통일 |
| 공격이 끝나도 검 판정이 남음 | 일부 전환에서 판정 끄기 이벤트 누락 | 공격 애니메이션 밖에서 자동으로 끔 |
| ML-Agents BC(0.1초 단위 학습)가 한 번도 공격하지 않음 | 표본 구성 | 결정 시점 표본으로 학습 |

## 결과

### 게임 평가 (최종)

각 컨트롤러가 같은 대본 상대와 300판(시드 고정 3회 × 100판)을 했습니다.

| 컨트롤러 | 설명 |
|---|---|
| Random | 무작위 행동 |
| FSM | 직접 작성한 상태 기계 |
| FM | 상태를 보지 않고 사람의 행동 빈도로 추출 |
| ML | 사람 플레이를 학습한 MLP |
| MLAdj | ML과 같은 모델, 추론 때 logit 보정 |
| MLA-DP | 같은 표본으로 학습한 Unity ML-Agents BC |

| 컨트롤러 | 승률 [95% CI] | JS (학습 데이터) | 조건부 JS (학습 데이터) | JS (별도 사람 데이터) | 조건부 JS (별도 사람 데이터) | 방어 반응성 |
|---|---|---|---|---|---|---|
| Random | 38.7% [33.3–44.3] | 0.126 | 0.171 | 0.053 | 0.171 | 0.050 |
| FSM | 68.7% [63.2–73.7] | 0.260 | 0.383 | 0.150 | 0.382 | 1.000 |
| FM | 2.0% [0.9–4.3] | 0.009 | 0.055 | 0.059 | 0.172 | 0.011 |
| ML | 16.3% [12.6–20.9] | 0.084 | 0.104 | 0.067 | 0.075 | 0.245 |
| MLAdj | 5.0% [3.1–8.1] | 0.020 | 0.030 | 0.051 | 0.063 | 0.199 |
| MLA-DP | 4.0% [2.3–6.9] | 0.022 | 0.020 | 0.048 | 0.062 | 0.205 |
| 사람 | 89.0% [81.4–93.7] (100판) | | | | | 0.202 (학습), 0.141 (별도) |

- **JS:** 행동 분포의 Jensen-Shannon divergence. 낮을수록 사람에 가깝습니다.
- **조건부 JS:** 상대 공격 여부와 거리로 나눠 계산한 JS.
- **방어 반응성:** P(상대가 공격할 때 방어) − P(그 외에 방어).
- **별도 사람 데이터:** 같은 상대와 한 100판. 학습에 쓰지 않았습니다.

해석:

- FM은 학습 데이터와의 행동 분포 차이가 가장 작지만 상대에게 거의 반응하지 않습니다 (0.011).
- logit 보정(MLAdj)은 네 가지 JS 모두에서 ML보다 사람에 가까웠지만 승률은 낮았습니다.
- MLAdj와 MLA-DP는 비슷합니다. 유의한 차이는 학습 데이터 기준 조건부 JS뿐입니다.
- 모방한 NPC는 FSM, Random, 사람보다 훨씬 적게 이깁니다.

### 행동 예측

로그 파일 단위 5-fold × 5 seed (25회, 평균 ± 표준편차). 참여자 1명, 9개 로그 파일, 결정 표본 6,274개. seed마다 분할은 같아서 25회는 서로 독립이 아닙니다.

| 지표 | MLP | 최빈 클래스 기준선 |
|---|---|---|
| Macro-F1 | 0.264 ± 0.028 | 0.055 ± 0.009 |
| Balanced accuracy | 0.298 ± 0.032 | 0.102 ± 0.005 |
| Accuracy | 0.311 ± 0.042 | 0.370 ± 0.062 |

Accuracy는 25회 중 17회에서 기준선보다 낮았습니다. 클래스 가중치가 흔한 Idle 대신 드문 행동을 맞히도록 만들기 때문입니다.

## 한계

- 사람 데이터는 모두 참여자 1명의 것입니다.
- 학습 데이터는 타격 규칙을 통일하기 전에 녹화해서 다시 수집해야 합니다.
- 행동 통계로 행동 유사성만 쟀습니다. 사람이 느끼는 "사람 같음"은 재지 않았고, 블라인드 사용자 평가도 하지 않았습니다.

## 다음 실험

- 통일한 타격 규칙에서 여러 사람의 데이터를 다시 수집
- 모방에 필요한 데이터 양 비교
- 난이도를 맞춘 상태에서 재미와 사람 같음을 사용자 평가
- 화면을 보고 플레이하는 에이전트
- 촉각 피드백을 더한 XR 대전

## 재현

원본 데이터는 `data/`에 있고 설명은 `data/README.md`에 있습니다. 프로젝트 루트에서 실행합니다.

```bash
python Tools/train.py --data data/human --out Assets/player_ai.onnx
python Tools/analyze_conditional.py --decisions "data/matches_swordcollider_v2/decisions_*.csv" "data/matches_mlagents_bc/decisions_*.csv" --matches "data/matches_swordcollider_v2/matches_*.csv" "data/matches_mlagents_bc/matches_*.csv" --human data/human
```

별도 사람 데이터 기준은 두 번째 명령에 `--human data/human_baseline`을 씁니다. 전체 보고서는 `Tools/results/`에 있습니다.

## 화면

<img width="183" alt="Slash" src="https://github.com/user-attachments/assets/a0db54de-243f-4ebb-a3c9-53808638d7ad" />
<img width="175" alt="Shield and jump" src="https://github.com/user-attachments/assets/dfd17fb2-5598-4214-9835-2f49161dddda" />
<img width="288" alt="AI tracking" src="https://github.com/user-attachments/assets/28566b87-99fa-4181-aebc-9c99a46c1eea" />

[시연 영상 (이전 버전)](https://drive.google.com/file/d/1mm_qhzdvw99q1qXaASs0vNn-2HXXiql6/view?usp=drive_link)

## 변경 기록

- **2026-11:** 타격 판정을 통일하고 검 판정 버그를 고쳐 다시 평가했습니다 (1,500판 + ML-Agents 기준선 600판). 위 결과가 최종이며, 이전 900판 결과와 "ML NPC가 가장 사람 같다"는 해석은 쓰지 않습니다.
- **2026-10:** Unity 6.3 LTS와 Sentis 2.6으로 옮기고 데이터를 다시 수집했습니다. 이전의 테스트 정확도 93.47%는 철회했습니다.

평가 설계(Brain 교체 구조, 공통 실행기, 고정 시드의 대본 상대, 조건 라벨 로그, 원본 데이터 공개)는 [LLM-unity-DualArena](https://github.com/Lezo-Jong/LLM-unity-DualArena)의 방식을 따랐습니다. NPC의 의사결정은 LLM이 아니라 행동 모방(MLP)입니다.
