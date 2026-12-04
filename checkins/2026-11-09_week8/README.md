# Week 8 check-in (November 9, 2026)

Team: Hasset Admasu, Aniyah, Adonay, Nathnael

**This week:** we merged `second_yellow_card` into `red_card`, froze the label set at 21 event types, and reran the baseline once. We also tested shorter windows on validation and connected the classifier to the commentary generator. The 2022-23 season hold-out is still untouched.

## 1. Frozen label set and the single rerun

The BiLSTM was again chosen on validation macro-F1 (0.387 ± 0.010) and evaluated once on the 38 test matches (2,310 events).

| Run | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|
| Before the merge (22 types) | 0.498 ± 0.014 | 0.384 ± 0.018 | 0.389 ± 0.020 |
| **Frozen (21 types)** | **0.517 ± 0.001** | **0.399 ± 0.011** | **0.396 ± 0.007** |

These are test results, mean ± sd over 3 seeds. The majority-class baseline is 0.160. The test matches contain no second yellow cards, so the test events are the same in both runs. The 95% interval from resampling test matches is 0.497–0.536 for accuracy and 0.380–0.431 for macro-F1. The merge did not hurt, and any gain is within noise. Files: [classification report](results/sequence_classification_report.txt), [test by seed](results/sequence_test_by_seed.csv), [validation by model](results/sequence_results.csv).

The rare types `throw_in` (7 test events), `red_card` (3) and `penalty` (9) still score an F1 of 0. As agreed, `throw_in` is reported as not reliably learnable rather than dropped.

## 2. Window length and look-ahead

We retrained the BiLSTM on shorter windows, cut from the saved features, and compared them on validation only:

| Window (s before / after) | Val macro-F1 | Val accuracy | File |
|---|---|---|---|
| 30 / 30 (current) | 0.387 ± 0.010 | 0.479 | [window_full.txt](results/window_full.txt) |
| 30 / 10 | 0.351 ± 0.010 | 0.450 | [window_b30_a10.txt](results/window_b30_a10.txt) |
| 30 / 5 | 0.333 ± 0.011 | 0.443 | [window_b30_a5.txt](results/window_b30_a5.txt) |
| 30 / 0 | 0.286 ± 0.006 | 0.384 | [window_b30_a0.txt](results/window_b30_a0.txt) |
| 15 / 15 | 0.336 ± 0.009 | 0.447 | [window_b15_a15.txt](results/window_b15_a15.txt) |
| 10 / 10 | 0.319 ± 0.008 | 0.417 | [window_b10_a10.txt](results/window_b10_a10.txt) |

- **Shorter windows are worse,** so we keep the full window.
- **The model needs to see what happens after the event.** With no look-ahead, macro-F1 drops from 0.387 to 0.286; ten seconds of look-ahead brings it back to 0.351. For live commentary, a delay of about 10 seconds would keep most of the accuracy.

## 3. Commentary from the classifier

The commentary generator now takes the event type only from the classifier's prediction. Its other inputs are pre-match facts: team names, venue and appointed referee. Event times are still the annotated ones, so this is not yet live.

Each event is stated plainly, hedged ("it looks like a defender has cleared the ball") or replaced by a neutral line. The confidence cut-offs come from validation predictions only.

| Tier | Events | Share | Accuracy |
|---|---|---|---|
| Plain | 447 | 19.4% | 81.2% |
| Hedged | 1,629 | 70.5% | 47.0% |
| Neutral | 234 | 10.1% | 27.8% |

These figures are from the test matches, seed 42; the other two seeds give the same picture. About one line in five can be said with confidence, and those lines are right four times out of five.

## Next week

1. Try encoding the whole frame instead of the centre crop.
2. Extend training beyond the 255 Premier League matches.
3. Prototype finding events in a running match, using the 10-second look-ahead.

## Questions

1. Is a 10-second delay acceptable for the "live" commentary goal?
2. Is hedged wording suitable for low-vision listeners, or would they prefer fewer, more reliable lines?

No video, frames or annotations are in this repository. The dataset is under its access agreement.
