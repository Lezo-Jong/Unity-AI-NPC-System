# Unity-AI-NPC-System

> **2026-11 업데이트:** 타격 판정을 모든 캐릭터에 같게(검이 상대 몸에 닿을 때) 고치고, 공격이 끝난 뒤에도 검 판정이 남던 버그를 수정해 평가를 다시 했습니다(1,500판 + ML-Agents 기준선 600판). 아래 결과는 이 최종 평가입니다. 이전 900판 결과와 "ML NPC가 가장 사람 같다"는 해석은 더 이상 사용하지 않습니다.
>
> 2026-10에 Unity 6.3 LTS와 Unity Sentis 2.6(패키지 com.unity.ai.inference)으로 이전하고 데이터를 다시 수집했습니다. 그 이전 버전의 테스트 정확도 93.47%는 평가 방식의 문제로 철회했습니다.
>
> 평가 설계는 후속 연구 [LLM-unity-DualArena](https://github.com/Lezo-Jong/LLM-unity-DualArena)의 방식을 따랐습니다. Brain 교체 구조와 공통 실행기, 고정 시드의 대본 상대, 조건 라벨이 붙은 로그, 원본 데이터 공개가 그 예입니다. 다만 NPC의 의사결정은 LLM이 아니라, 이 프로젝트의 원래 방식인 사람 플레이 로그 기반 행동 모방(MLP)입니다.

AI-driven NPC behavior system in Unity using PyTorch, ONNX, and Unity Sentis (the successor of Barracuda).

## Overview

This project implements an NPC combat system for PvP interactions in Unity.
A multi-layer perceptron is trained on logged human play (behavioral cloning) and drives the NPC in real time.
The learned NPC is compared with rule-based, random, frequency-matched and Unity ML-Agents baselines in controlled, seeded matches.

- Unity 6.3 LTS (6000.3.26f1), Unity Sentis 2.6.1 (`com.unity.ai.inference`)
- PyTorch 2.8.0, ONNX opset 15

## Features

- Player behavior logging (`CombatDataLogger`, 10 Hz, 19 features + 10 action classes)
- Deep learning model training (`Tools/train.py`, decision-point samples, cross-validation grouped by log file)
- ONNX integration (`MLBrain`, CPU backend, softmax sampling)
- Real-time AI inference (about 0.09 ms per decision, no fallbacks in the final evaluation)
- Animation-based combat system (the player and the NPCs follow the same animation-lock and combo rules)
- Optional logit adjustment at inference (`MLBrain.logitAdjust`), without retraining
- Unified hit registration for all agents (sword to body contact)
- Automated evaluation (`MatchRunner`, `Tools/analyze_conditional.py`, `Tools/time_metrics.py`)

## System Architecture
<img width="600" alt="System Architecture" src="docs/System%20Architecture.png" />


## AI Decision Flow

<img width="341" height="281" alt="AI Decision Flow" src="https://github.com/user-attachments/assets/b88dd3e7-46bd-4d79-ab32-ced183b9e19b" />


## Combat Demo
<img width="183" height="169" alt="Slash" src="https://github.com/user-attachments/assets/a0db54de-243f-4ebb-a3c9-53808638d7ad" />
<img width="175" height="176" alt="Shied   Jump" src="https://github.com/user-attachments/assets/dfd17fb2-5598-4214-9835-2f49161dddda" />
<img width="288" height="248" alt="AI tracking" src="https://github.com/user-attachments/assets/28566b87-99fa-4181-aebc-9c99a46c1eea" />


## Result

### Action prediction

5-fold cross-validation grouped by log file × 5 seeds (25 runs, mean ± SD). The data are from one participant: 7 sessions in 9 log files, 6,274 decision samples. The partitions are the same for every seed (seeds change only the network initialization and batch order), so the runs are not independent.

| Metric | MLP | Majority-class baseline |
|---|---|---|
| Macro-F1 | 0.264 ± 0.028 | 0.055 ± 0.009 |
| Balanced accuracy | 0.298 ± 0.032 | 0.102 ± 0.005 |
| Accuracy | 0.311 ± 0.042 | 0.370 ± 0.062 |

Accuracy was below the majority-class baseline in 17 of the 25 runs, because the class weighting trades accuracy on the frequent Idle class for rarer actions.

The earlier figure of 93.47% test accuracy came from a single random split in which the current action leaked into the inputs, so it has been withdrawn.

### Gameplay evaluation (final)

Each controller played 300 matches (3 seeded runs x 100) against the same scripted reference opponent.

| Controller | What it does |
|---|---|
| Random | Picks a random action |
| FSM | Hand-written finite state machine |
| FM | Ignores the state and samples actions with the human action frequencies |
| ML | MLP trained on human play |
| MLAdj | Same model as ML, with logit adjustment to undo the shift toward rare actions |
| MLA-DP | Unity ML-Agents behavioral cloning on the same decision samples |

| Controller | Win rate [95% CI] | JS to training data | Conditional JS to training data | JS to held-out human | Conditional JS to held-out human | Defensive reactivity |
|---|---|---|---|---|---|---|
| Random | 38.7% [33.3–44.3] | 0.126 | 0.171 | 0.053 | 0.171 | 0.050 |
| FSM | 68.7% [63.2–73.7] | 0.260 | 0.383 | 0.150 | 0.382 | 1.000 |
| FM | 2.0% [0.9–4.3] | 0.009 | 0.055 | 0.059 | 0.172 | 0.011 |
| ML | 16.3% [12.6–20.9] | 0.084 | 0.104 | 0.067 | 0.075 | 0.245 |
| MLAdj | 5.0% [3.1–8.1] | 0.020 | 0.030 | 0.051 | 0.063 | 0.199 |
| MLA-DP | 4.0% [2.3–6.9] | 0.022 | 0.020 | 0.048 | 0.062 | 0.205 |
| Human | 89.0% [81.4–93.7] (100 matches) | | | | | 0.202 (training), 0.141 (held-out) |

- **JS**: Jensen-Shannon divergence of the action distribution. Lower is closer to the human.
- **Conditional JS**: the same, split by situation (opponent attacking or not, and distance).
- **Defensive reactivity**: P(defend when the opponent attacks) minus P(defend otherwise).
- **Held-out human**: the demonstrator's 100 matches against the same opponent, not used for training.

What the results show:

- Matching action frequencies alone is not enough. FM has the lowest JS to the training data but almost no reaction to the opponent (0.011).
- Logit adjustment helps. MLAdj is closer to the human than ML in all four JS measures.
- MLAdj is closer than FM in conditional JS against both references.
- MLAdj and MLA-DP perform similarly. Their JS differs significantly only in conditional JS to the training data, where MLA-DP is lower.
- Imitation does not make a strong opponent. The learned NPCs win far less often than FSM, Random and the human.

ML-Agents BC trained on every 0.1 s step (MLA-Tick) never attacked (win rate 0%), so training on decision points mattered.

Limitations:

- All human data come from one participant.
- The training demonstrations were recorded before the hit rule was unified, so they should be collected again.
- Human-likeness was measured from action statistics only. No blind user study has been run.

Full reports are in `Tools/results/`.

## Reproduce

The raw data are in `data/`; see `data/README.md` for details. Run these commands from the project root:

```bash
python Tools/train.py --data data/human --out Assets/player_ai.onnx
python Tools/analyze_conditional.py --decisions "data/matches_swordcollider_v2/decisions_*.csv" "data/matches_mlagents_bc/decisions_*.csv" --matches "data/matches_swordcollider_v2/matches_*.csv" "data/matches_mlagents_bc/matches_*.csv" --human data/human
```

For the held-out human reference, run the second command with `--human data/human_baseline`.

## Demo Video

This video shows the previous version.

(https://drive.google.com/file/d/1mm_qhzdvw99q1qXaASs0vNn-2HXXiql6/view?usp=drive_link)

## Future Work

- Re-collect demonstrations under the unified hit rule, from multiple players
- Blind user study on human-likeness and enjoyment
- Adaptive NPC behavior
- Reinforcement Learning
- XR interaction with visual and haptic feedback
