# Week 9 check-in (November 16, 2026)

Team: Hasset Admasu, Aniyah, Adonay, Nathnael

**This week:** we tested encoding the whole frame instead of the centre crop. We then extended training from 255 Premier League matches to 1,449 matches, covering every competition in the dataset from 2017-18 to 2021-22. The 2022-23 season hold-out is still untouched.

## 1. Whole frame vs centre crop

DINOv2 normally sees a 224×224 square cut from the middle of each frame, about 43% of a widescreen broadcast. We added a whole-frame option (224×392) and retrained the BiLSTM on the 255 matches, comparing on validation only.

| Encoder input | Val macro-F1 (seeds 42 / 43 / 44) | Mean |
|---|---|---|
| Centre crop (current) | 0.389 / 0.376 / 0.395 | 0.387 ± 0.010 |
| Whole frame | 0.387 / 0.381 / 0.390 | 0.386 ± 0.005 ([file](results/crop_whole_frame_validation.txt)) |

The whole frame gave no gain and costs about 1.75× the GPU time, so we kept the centre crop.

## 2. Training on 1,449 matches

| Competition | Matches | Train | Val | Test |
|---|---|---|---|---|
| Premier League | 411 | 300 | 55 | 56 |
| Champions League | 340 | 255 | 41 | 44 |
| Serie A | 274 | 208 | 31 | 35 |
| Bundesliga | 181 | 137 | 27 | 17 |
| La Liga | 164 | 123 | 17 | 24 |
| Ligue 1 | 79 | 60 | 9 | 10 |
| **Total** | **1,449** | **1,083** | **180** | **186** |

Every match from 2022-23 onwards is left out, in all competitions. This keeps the reserved 2022-23 Premier League season unseen; the Champions League 2022-23, for example, has the same Premier League teams. 1,111 events from 32 halves that failed the frame-timing check are also left out, which removes two test matches entirely. That leaves 95,648 events: 71,596 train, 12,140 validation and 11,912 test, from 184 test matches.

## 3. Results

The BiLSTM was again best on validation, with macro-F1 0.454 ± 0.006. The Transformer reached 0.436, the temporal CNN 0.426 and the mean-pool MLP 0.334. Only the BiLSTM was evaluated on test, once.

| Training data | Test matches | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|---|
| 255 matches (last week) | 38 | 0.517 ± 0.001 | 0.399 ± 0.011 | 0.396 ± 0.007 |
| 1,449 matches, same 38 test matches | 38 | 0.568 ± 0.005 | 0.440 ± 0.001 | 0.443 ± 0.006 |
| **1,449 matches, all test matches** | 184 | **0.561 ± 0.001** | **0.444 ± 0.002** | **0.436 ± 0.007** |

These are means ± sd over 3 seeds. The majority-class baseline is 0.157. Files: [classification report](results/sequence_classification_report.txt), [test by seed](results/sequence_test_by_seed.csv), [validation by model](results/sequence_results.csv).

- **More data is the biggest gain so far.** On the same 38 test matches, macro-F1 rises from 0.399 to 0.440; the 95% interval from resampling those matches is 0.420–0.466. On all 184 test matches it is 0.433–0.455.
- **It holds across competitions.** Test macro-F1 ranges from 0.418 (La Liga) to 0.462 (Premier League), and every season from 2017-18 to 2021-22 scores between 0.428 and 0.463.
- **Rare types.** `red_card` is recognised for the first time (F1 0.087, 45 test events), and `penalty` reaches 0.228. `throw_in` still scores 0.
- **Correction to last week:** `penalty` scored 0 on test for one seed only; the mean over 3 seeds was 0.162.

## Next week

1. Rerun the commentary generator with the 1,449-match model, re-choosing the confidence cut-offs on validation.
2. Prototype finding events in a running match.
3. Once the models are fixed, score the reserved 2022-23 Premier League season once.

## Questions

1. Should we score the 2022-23 hold-out now, or only after the live-detection work?
2. After the hold-out has been scored, may we add the 423 later-season matches for a final model?

No video, frames or annotations are in this repository. The dataset is under its access agreement.
