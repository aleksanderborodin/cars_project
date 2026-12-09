# All 39 conditions on the same 20 development tracks

See the [method, cohort and exclusion rules](../../docs/COURSE_DEFENSE_2026-12-09.md). Each row represents 20 saved episodes, matched by the unique simulator track ID. `PPO 0/1/2` are training runs, and `stream 0/1/2` are independent random-action selection streams, not new actors. Reward includes all episodes, regardless of finish.

[Per-track values](paired20.json) · [Aggregation script](paired20.py)

| Condition | Mean official reward | Finishes / 20 |
|---|---:|---:|
| Initial Python controller | 613.21 | 6 |
| Grid-selected Python controller | 729.70 | 1 |
| Evolved Python controller · round 17 | 855.32 | 9 |
| PPO 0 · direct | 863.55 | 8 |
| PPO 0 · constant correction | 860.45 | 12 |
| PPO 0 · random 7 · stream 0 | 183.10 | 0 |
| PPO 0 · random 7 · stream 1 | 205.65 | 0 |
| PPO 0 · random 7 · stream 2 | 250.52 | 0 |
| PPO 0 · random 21 · stream 0 | 260.19 | 0 |
| PPO 0 · random 21 · stream 1 | 224.09 | 0 |
| PPO 0 · random 21 · stream 2 | 168.94 | 0 |
| PPO 0 · search 7 | 885.70 | 14 |
| PPO 0 · search 21 | 905.94 | 17 |
| PPO 1 · direct | 880.05 | 8 |
| PPO 1 · constant correction | 868.42 | 6 |
| PPO 1 · random 7 · stream 0 | 232.28 | 0 |
| PPO 1 · random 7 · stream 1 | 240.15 | 0 |
| PPO 1 · random 7 · stream 2 | 312.79 | 0 |
| PPO 1 · random 21 · stream 0 | 300.05 | 0 |
| PPO 1 · random 21 · stream 1 | 269.15 | 0 |
| PPO 1 · random 21 · stream 2 | 213.90 | 0 |
| PPO 1 · search 7 | 860.90 | 9 |
| PPO 1 · search 21 | 882.06 | 14 |
| PPO 2 · direct | -20.32 | 0 |
| PPO 2 · constant correction | -20.32 | 0 |
| PPO 2 · random 7 · stream 0 | -25.70 | 0 |
| PPO 2 · random 7 · stream 1 | -25.70 | 0 |
| PPO 2 · random 7 · stream 2 | -24.80 | 0 |
| PPO 2 · random 21 · stream 0 | -24.80 | 0 |
| PPO 2 · random 21 · stream 1 | -24.80 | 0 |
| PPO 2 · random 21 · stream 2 | -26.59 | 0 |
| PPO 2 · search 7 | -18.63 | 0 |
| PPO 2 · search 21 | -15.56 | 0 |
| PPO 0 · colored shooting | 884.86 | 14 |
| PPO 0 · policy-guided iCEM | 634.13 | 3 |
| PPO 0 · search 7, quarter penalties | 899.09 | 13 |
| PPO 0 · search 7, zero penalties | 881.19 | 6 |
| PPO 1 · search 7, quarter penalties | 865.47 | 9 |
| PPO 1 · search 7, zero penalties | 821.67 | 8 |
