# Unity-AI-NPC-System

English | [한국어](README.ko.md)

A sword-duel NPC in Unity that learns from logged human play (behavioral cloning with an MLP), compared with baselines in controlled, seeded matches.

## At a glance

- **Built:** gameplay logging (10 Hz) → training → ONNX → real-time in-game inference → automated match evaluation
- **Found:** matching action frequencies alone did not make the NPC react to its opponent. The learned NPCs were much weaker than the human.
- **Open:** the data come from one participant, and neither perceived human-likeness nor enjoyment has been evaluated yet.

| Environment | Version |
|---|---|
| Unity | 6.3 LTS (6000.3.26f1), Unity Sentis 2.6.1 (`com.unity.ai.inference`) |
| Training | PyTorch 2.8.0, ONNX opset 15 |

## Architecture

<img width="600" alt="System Architecture" src="docs/System%20Architecture.png" />

<img width="341" alt="AI Decision Flow" src="https://github.com/user-attachments/assets/b88dd3e7-46bd-4d79-ab32-ced183b9e19b" />

| Role | Where |
|---|---|
| Gameplay logging (19 features, 10 actions) | `CombatDataLogger` |
| Training (decision-point samples, cross-validation grouped by log file) | `Tools/train.py` |
| In-game inference (CPU, softmax sampling, about 0.09 ms per decision) | `MLBrain` |
| Automated matches | `MatchRunner` |
| Analysis | `Tools/analyze_conditional.py`, `Tools/time_metrics.py`, `Tools/robustness_checks.py` |

## Problems found and fixed

| Problem | Cause | Fix |
|---|---|---|
| The trained model did not drive the NPC (early version) | The inference input was never filled and the output was only logged | Rebuilt so that inference results are executed as actions |
| 93.47% test accuracy (withdrawn) | A single random split, with the current action leaking into the inputs | Cross-validation grouped by log file, decision-point samples |
| The learned NPC was passive | Movement state updates, agent avoidance distance, action selection | Fixed all three |
| Hit rules differed between characters | A large trigger sphere on the NPC also counted as a hit | Everyone is hit only when the sword touches the body |
| The sword stayed active after an attack | The disable event was skipped at some transitions | Automatically disabled outside attack animations |
| ML-Agents BC trained on every 0.1 s step never attacked | Sample construction | Trained on decision-point samples |

## Results

### Gameplay evaluation (final)

Each controller played 300 matches (3 seeded runs × 100) against the same scripted opponent.

| Controller | Description |
|---|---|
| Random | Random actions |
| FSM | Hand-written finite state machine |
| FM | Ignores the state and samples with the human action frequencies |
| ML | MLP trained on human play |
| MLAdj | Same model as ML, with logit adjustment at inference |
| MLA-DP | Unity ML-Agents behavioral cloning on the same samples |

| Controller | Win rate [95% CI] | JS to training data | Conditional JS to training data | JS to held-out human | Conditional JS to held-out human | Defensive reactivity |
|---|---|---|---|---|---|---|
| Random | 38.7% [33.3–44.3] | 0.126 | 0.171 | 0.053 | 0.171 | 0.050 |
| FSM | 68.7% [63.2–73.7] | 0.260 | 0.383 | 0.150 | 0.382 | 1.000 |
| FM | 2.0% [0.9–4.3] | 0.009 | 0.055 | 0.059 | 0.172 | 0.011 |
| ML | 16.3% [12.6–20.9] | 0.084 | 0.104 | 0.067 | 0.075 | 0.245 |
| MLAdj | 5.0% [3.1–8.1] | 0.020 | 0.030 | 0.051 | 0.063 | 0.199 |
| MLA-DP | 4.0% [2.3–6.9] | 0.022 | 0.020 | 0.048 | 0.062 | 0.205 |
| Human | 89.0% [81.4–93.7] (100 matches) | | | | | 0.202 (training), 0.141 (held-out) |

- **JS:** Jensen-Shannon divergence of the action distribution. Lower is closer to the human.
- **Conditional JS:** JS split by whether the opponent is attacking and by distance.
- **Defensive reactivity:** P(defend when the opponent attacks) − P(defend otherwise).
- **Held-out human:** 100 matches against the same opponent, not used for training.

What the results show:

- FM has the smallest action-distribution gap to the training data but almost no reaction to the opponent (0.011).
- Logit adjustment (MLAdj) was closer to the human than ML in all four JS measures, but won less often.
- MLAdj and MLA-DP perform similarly. The only significant difference is in conditional JS to the training data.
- The imitation NPCs win far less often than FSM, Random and the human.

### Action prediction

5-fold cross-validation grouped by log file × 5 seeds (25 runs, mean ± SD). One participant, 9 log files, 6,274 decision samples. The partitions are the same for every seed, so the 25 runs are not independent.

| Metric | MLP | Majority-class baseline |
|---|---|---|
| Macro-F1 | 0.264 ± 0.028 | 0.055 ± 0.009 |
| Balanced accuracy | 0.298 ± 0.032 | 0.102 ± 0.005 |
| Accuracy | 0.311 ± 0.042 | 0.370 ± 0.062 |

Accuracy was below the baseline in 17 of the 25 runs, because class weighting favors rarer actions over the frequent Idle class.

## Limitations

- All human data come from one participant.
- The demonstrations were recorded before the hit rule was unified, so they should be collected again.
- Only behavioral similarity was measured, from action statistics. Perceived human-likeness was not tested, and no blind user study has been run.

## Next experiments

- Re-collect data from several players under the unified hit rule
- Compare how much data imitation needs
- User study on enjoyment and human-likeness with matched difficulty
- An agent that plays from the screen
- XR duels with haptic feedback

## Reproduce

The raw data are in `data/`; see `data/README.md`. Run from the project root:

```bash
python Tools/train.py --data data/human --out Assets/player_ai.onnx
python Tools/analyze_conditional.py --decisions "data/matches_swordcollider_v2/decisions_*.csv" "data/matches_mlagents_bc/decisions_*.csv" --matches "data/matches_swordcollider_v2/matches_*.csv" "data/matches_mlagents_bc/matches_*.csv" --human data/human
```

For the held-out human reference, use `--human data/human_baseline` in the second command. Full reports are in `Tools/results/`.

## Screenshots

<img width="183" alt="Slash" src="https://github.com/user-attachments/assets/a0db54de-243f-4ebb-a3c9-53808638d7ad" />
<img width="175" alt="Shield and jump" src="https://github.com/user-attachments/assets/dfd17fb2-5598-4214-9835-2f49161dddda" />
<img width="288" alt="AI tracking" src="https://github.com/user-attachments/assets/28566b87-99fa-4181-aebc-9c99a46c1eea" />

[Demo video (previous version)](https://drive.google.com/file/d/1mm_qhzdvw99q1qXaASs0vNn-2HXXiql6/view?usp=drive_link)

## Change log

- **2026-11:** Unified hit registration, fixed the lingering sword hitbox and re-ran the evaluation (1,500 matches + 600 matches for the ML-Agents baselines). The results above are final. The earlier 900-match results and the reading that the ML NPC is the most human-like are no longer used.
- **2026-10:** Moved to Unity 6.3 LTS and Sentis 2.6 and re-collected the data. The earlier 93.47% test accuracy has been withdrawn.

The evaluation design (swappable brains, a shared executor, a seeded scripted opponent, condition-labelled logs, published raw data) follows [LLM-unity-DualArena](https://github.com/Lezo-Jong/LLM-unity-DualArena). The NPC decides by behavioral cloning (MLP), not by an LLM.
