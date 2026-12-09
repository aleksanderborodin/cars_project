# CarRacing course defense: package and matched comparison

This package documents two distinct experiments: (A) action selection by programmed physics around frozen recurrent PPO policies and (B) agentic evolution of a local Python controller between races. This is development evidence, not a final-test evaluation.

## Final materials

- [Editable PowerPoint](../reports/course_project/CarRacing-Defense-RU.pptx): 20 slides, including four reserve slides. Slide 14 compares the main methods on the same 20 tracks. Slide 15 contains the three-controller Kiln replay. The presentation includes speaker notes and both videos.
- [Slides PDF](../reports/course_project/CarRacing-Defense-RU.pdf): static export of the PowerPoint.
- [Standalone report PDF](../reports/course_project/CarRacing-Report-RU.pdf): experimental context, mathematical setup, protocols, both result sets, and the matched table on page 13.
- [Presentation plan](../reports/course_project/DEFENSE-RUN-OF-SHOW-RU.md): approximately ten minutes including the videos.
- [Opening demonstration](../reports/course_project/CarRacing-Kiln-Opener.mp4) and [matched replay](../reports/course_project/CarRacing-Kiln-Comparison-RU.mp4): separate MP4 files for playback if the presentation software does not play embedded media. The opening film is the existing Kiln demonstration, not part of either score table.
- [All 39 conditions](../reports/course_project_source/paired20.md) and [matched episode data](../reports/course_project_source/paired20.json): machine-readable and reviewable versions of the same-track analysis.

## Comparison on the exact same 20 tracks

The panel is the 20 development tracks specified for the evolution assessment. Its order and IDs were taken from the frozen assessment records, not selected by looking for favorable results. The join uses **track IDs**, not row numbers: IDs must be unique in each input, all 20 must be present, and the development-partition digest and local protocol identifier must match. The local sensor is a 30 m road/visibility mask with ego inputs, and all methods execute one action for up to four native frames. The handwritten/evolved controllers derive features from the mask; PPO processes it with a learned encoder. Equal evaluation inputs and tracks do not imply equal training, tuning, or inference budgets.

| Controller | Mean official reward | Finishes / 20 |
|---|---:|---:|
| Initial Python controller | 613.21 | 6 |
| Python controller selected by parameter grid | 729.70 | 1 |
| Evolved Python controller, round 17 | **855.32** | **9** |
| PPO 0, direct | 863.55 | 8 |
| PPO 1, direct | 880.05 | 8 |
| PPO 2, direct | −20.32 | 0 |
| PPO 0 + search 7 | 885.70 | 14 |
| PPO 1 + search 7 | 860.90 | 9 |
| PPO 2 + search 7 | −18.63 | 0 |
| PPO 0 + search 21 | **905.94** | **17** |
| PPO 1 + search 21 | 882.06 | 14 |
| PPO 2 + search 21 | −15.56 | 0 |

**Answer:** Round 17 beat its parent and its grid baseline. Compared with the two competent direct PPO runs, it finished one more race than each, but earned a lower mean reward than either. Search 21 on PPO 0 and PPO 1 beat it in both metrics. The third PPO training run did not learn to finish. The 200-track comparison remains the broader analysis of how adding search changes a given PPO policy; the numbers above must not be mixed with those 200-track averages.

### Accounting and provenance

| Input | Treatment | Retained observations |
|---|---|---:|
| [Frozen PPO campaign](RESULTS_2026-10-31.md) | For each of 30 conditions, retain the 20 matching tracks and exclude the other 180. Check recorded SHA-256 digests of the original metrics and config. Keep all three trained policies and all random streams. | 600 of 6,000 |
| [Evolution assessment](AGENTIC_LOCAL_2026-12-08.md) | Match all 20 episodes for each of the three frozen controllers. The six selection tracks are not part of the assessment. | 60 of 60 |
| [Sequence optimizer comparison](SEQUENCE_SEARCH_2026-10-29.md) | Include the new colored shooting and iCEM conditions. The copied direct and knot-search rows duplicate conditions already counted above. | 40 of 80 |
| [Penalty-weight pilot](OBJECTIVE_ALIGNMENT_2026-10-30.md) | Include the quarter- and zero-penalty search variants for PPO 0 and 1, after verifying input digests. Direct and original-penalty search rows are not counted a second time. | 80 of 160 |
| **Total** | **39 conditions × 20 paired development tracks. Failed and unfinished episodes remain in the reward means.** | **780** |

The report groups the three random streams per actor and budget into one readable cell; that cell summarizes 60 runs, while the detailed table gives all three 20-run results separately. Native pixels, full-map methods, and privileged geometry interventions are not rows in this table: their inputs differ. No final-test or user-only ranking output is included. The comparison was assembled after the experiments; it is not a new confirmatory run or a comparison at matched training or compute budgets.

## Replay and reproducibility

Track 15 uses the same saved semantics as the table. Replaying the frozen local controllers reproduced rewards, finish flags, frame counts, and off-road frame counts; these replays are for visualization only and add no observations to the table.

| Controller | Official reward | Frames | Outcome |
|---|---:|---:|---|
| PPO 0 direct | 861.24 | 1,000 | No finish |
| Evolved controller, round 17 | 909.30 | 907 | Finish |
| PPO 0 + search 21 | 914.60 | 854 | Finish |

The [artifact source notes](../reports/course_project_source/README.md) give the aggregation and rendering commands, inputs that remain workstation-local, and which source files are templates rather than a round-trip representation of hand edits to the official PPTX.
