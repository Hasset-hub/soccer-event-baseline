# Weekly check-ins

One folder per week: what was done, results with their numbers, and the questions for the next meeting. The pipeline code is in [AcaiLab/Soccer, branch `cleanup/dino-contrastive`](https://github.com/AcaiLab/Soccer/tree/cleanup/dino-contrastive). Each check-in links to that week's commits.

| Week | Date | Main point |
|---|---|---|
| [6](2026-10-26_week6/README.md) | Oct 26, 2026 | Baselines on 255 matches with macro-F1 and balanced accuracy; per-class F1 with class counts; 2022-23 reserved as the season hold-out; model selection by macro-F1 |
| [7](2026-11-02_week7/README.md) | Nov 2, 2026 | Final macro-F1 baseline; overlapping events explain part of the errors; a class-weighted loss does not help |
| [8](2026-11-09_week8/README.md) | Nov 9, 2026 | Label set frozen at 21 types and rerun once; the full ±30 s window is best; commentary from the classifier's predictions |
| [9](2026-11-16_week9/README.md) | Nov 16, 2026 | Whole frame gives no gain over the centre crop; training on 1,449 matches from six competitions raises test macro-F1 to 0.444 |
| [10](2026-11-30_week10/README.md) | Nov 30, 2026 | How classifier errors become wrong commentary; new wording rules cut wrong lines from 43% to 28% and invented key events from 1.2% to 0.3% |

The data (videos, frames, annotations) is not in this repository: SoccerReplay-1988 is under an access agreement. Only aggregate results are published here.
