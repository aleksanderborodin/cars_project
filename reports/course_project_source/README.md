# Course defense source and verification

The [final deliverables](../course_project/) contain the edited PPTX, its static PDF export, the standalone Russian report, the two MP4s, and the run of show. The [defense record](../../docs/COURSE_DEFENSE_2026-12-09.md) explains the comparison and replay. The PPTX is the authoritative copy of the hand-edited slides: regenerating a template will not preserve those edits.

## Check the matched comparison

[paired20.json](paired20.json) stores the 20 development IDs in presentation-panel order and the corresponding `(official reward, finish)` pairs for 39 conditions. `raw` contains all individual conditions; `ppo` and `other` group the same data for presentation. [paired20.md](paired20.md) presents one row per condition. A fresh checkout can recompute summaries from the frozen JSON without extra simulator runs or access to private data:

```bash
uv run python - <<'PY'
import json
from statistics import mean
with open('reports/course_project_source/paired20.json') as f:
    data = json.load(f)
for method, rows in data['raw'].items():
    print(method, f'{mean(r for r, _ in rows):.2f}', f'{sum(ok for _, ok in rows)}/{len(rows)}')
PY
```

To re-create the snapshot from original episodes, run `uv run python reports/course_project_source/paired20.py` from the repository root on the workstation with the frozen `runs/` and the read-only recovery volume at the paths recorded in the October [comparison](../paper_search_2026-10-30/summary.json) and [objective-pilot provenance](../objective_alignment_2026-10-30/provenance.json). Do not run the evolution campaign to regenerate a table. The archived run copies and model checkpoints are not shipped in Git.

## Templates and exports

- `build_defense.py` is the earlier HTML layout/template and data helper. `build_course.py` creates the **19-slide base template**, not the official deck. `expanded_report.py` provides the longer report chapters. The official report adds the common-track table with `insert_paired20.py`.
- `insert_paired20.py` was a one-time assembly step. It expects the **19-slide edited input deck**, not the current 20-slide presentation. Use a work copy of that input and a separate output directory; do not rebuild over the final PPTX. For the static slides, use the final PowerPoint's PDF export, or `libreoffice --headless --convert-to pdf --outdir <separate-output-dir> <final-pptx>`.
- Generating the report and PDF templates requires Chrome and the local IBM Plex fonts in `~/.local/share/fonts/kiln`. For the PPTX template, use `uv run --with python-pptx==1.0.2 python reports/course_project_source/build_course.py --output <scratch.pptx>` (FFmpeg and the existing media required). HTML exports are generated, not tracked. Keep output paths separate from the final materials.
- `kiln_figures.py` uses the original diagram primitives and 3D icons under `~/Desktop/Kiln/tools`. The generated PNG and SVG figures are retained here, so the slide and report templates do not need to regenerate them on every build. The embedded IBM Plex font license is in the generated HTML; a copy is also [included here](IBM-Plex-LICENSE.txt).

## Kiln replay

`record_demo.py` is the earlier two-controller comparison, not the final film. `record_kiln_race.py` replays the frozen PPO 0 direct, PPO 0 search 21, and round-17 Python controllers on development track 15. It checks frozen code/model identities and saved return, finish, native-frame and off-road results before saving trajectories. Track geometry and positions are used by the renderer only and are not provided to the controllers. The [final comparison film](../course_project/CarRacing-Kiln-Comparison-RU.mp4) renders those trajectories with the same Kiln 3D scene and car assets as the opening film.

On the workstation, use a separate scratch directory and the unpacked Three.js `0.170.0` package (containing `build/` and `examples/jsm/`):

```bash
uv run python reports/course_project_source/record_kiln_race.py /path/to/scratch/race.json
uv run --with playwright python reports/course_project_source/render_kiln_race.py \
  /path/to/scratch/race.json /path/to/three-0.170.0 /path/to/scratch/comparison.mp4
```

Replay is a display artifact, not an additional evaluation point. The official score table uses the original saved episodes. The render needs Chrome, FFmpeg and the workstation's `~/Desktop/Kiln/tools/game` files; no external render service is used.
