# Week 10 check-in (November 30, 2026)

Team: Hasset Admasu, Aniyah, Adonay, Nathnael

**This week:** we measured how classification errors turn into wrong commentary, as suggested last week. We then changed the wording rules to cut confident wrong statements. All rules were chosen on validation; the test matches were scored once. The 2022-23 season hold-out is still untouched.

## 1. How often is the commentary wrong?

We score one line per event; all three audience versions make the same claim. That gives 11,792 test lines from 184 matches. A line is *misleading* when it is wrong **and** stated as fact. Misleading lines are split into four kinds: an invented goal, card or penalty; a real one described as routine; a related event from the same incident (for example, corner vs. deflected out for a corner); and a mix-up between two routine events.

With last week's rules:
- **43.3%** of test lines named the wrong event;
- **6.6%** were wrong and stated as fact;
- **1.2%** stated a goal, card or penalty that never happened, about 0.37 invented goals per match;
- **7.5%** pinned a wrong decision on the named match referee.

## 2. New wording rules, chosen on validation

1. **Say nothing when the model is probably wrong.** An event is named only where validation accuracy *at that confidence* (an isotonic fit) is at least 50%.
2. **Two options.** When neither guess alone is likely enough but the top two together are: "It looks like a goal has been scored, or possibly the attacking team has won a corner."
3. **A higher bar for goals, cards and penalties.** These are stated as fact only at 90% validation accuracy; other events need 80%.
4. **The referee is named on plain lines only.**

The rule sets were compared by cross-fitting: cut-offs were chosen on one half of the validation matches and scored on the other, then the halves were swapped.

| Validation | Old rules | + say nothing | + two options | + 90% bar (chosen) |
|---|---|---|---|---|
| Any wrong event named | 43.3% | **15.4%** | 27.6% | 27.6% |
| Wrong, stated as fact | 6.5% | 6.5% | 6.5% | **5.6%** |
| Invented key event, as fact | 1.2% | 1.2% | 1.2% | **0.3%** |
| False decision by named referee | 7.6% | 1.4% | 1.4% | **0.9%** |
| Nothing said | 0% | 45.5% | 9.0% | 9.0% |

"Say nothing" alone gives the fewest wrong lines but is silent on almost half the events. Two options bring silence down to 9%, and the 90% bar is the only change that reduces errors stated as fact.

## 3. Test results (scored once)

| Test, 184 matches | Old rules | New rules |
|---|---|---|
| Any wrong event named | 43.3 ± 0.1% | **28.4 ± 1.8%** |
| Wrong, stated as fact | 6.6 ± 0.3% | **5.7 ± 0.2%** |
| Invented goal, card or penalty, as fact | 1.2 ± 0.3% | **0.3 ± 0.1%** |
| False decision by named referee | 7.5 ± 0.6% | **0.8 ± 0.2%** |
| Nothing said | 0% | 9.4 ± 2.1% |
| Right event, one guess | 56.7% | 42.0% |
| Right event among two options | — | 20.2% |
| Plain goal claims that were true | 84.8% | 91.3% |

These are means ± sd over 3 seeds. Files: [summary of all rule sets](results/summary.json); key-event outcomes ([old](results/test_before_key_events.csv), [new](results/test_key_bar_key_events.csv)); plain-claim precision ([old](results/test_before_claim_precision.csv), [new](results/test_key_bar_claim_precision.csv)); [validation trade-off by plain-line bar](results/val_tradeoff_key_bar.csv).

- **A third fewer wrong lines, and far fewer harmful ones.** Invented goals fall from 0.37 to 0.11 per match.
- **Errors stated as fact drop only a little.** Most of those left are mix-ups between routine events. A 90% bar for every event would cut them to 1.4%, but only 15% of events would then be stated as fact.
- **The cost is caution.** Real goals stated plainly fall from 58% to 34%; most of the rest are hedged or given as one of two options.
- **Some errors need a better model, not better wording.** Red cards are still called something else 76% of the time.

## 4. Feature clusters on all matches

A t-SNE of the raw DINOv2 features of all 95,648 events (1,443 matches) groups more by broadcast than by event type. The adjusted Rand index of k-means clusters is 0.034 against event type, 0.037 against competition and 0.120 against match. The most similar event types by mean feature are clearance vs. goalkeeper save (cosine 0.98), foul leading to a penalty vs. penalty (0.95), and corner vs. deflected out for a corner (0.93).

## Response to last week's comments

1. **Hold-out:** the 2022-23 season will be scored once, after live event detection is final. Validation is used for all development until then.
2. **The 423 later matches:** they will be added afterwards as a separate model, keeping the evaluated model and its hold-out results.
3. **Effect of errors on commentary:** done this week (sections 1–3).

## Next week

1. Prototype live event detection with a sliding window, developed on validation, and extend this evaluation to false alarms.
2. Save trained model weights, so the model scored on the hold-out is kept unchanged.

## Questions

1. Is the chosen trade-off reasonable (fewer wrong lines, silence on 9% of events)?
2. Would a small human rating of about 100 generated lines be a useful addition to the automatic counts?

No video, frames or annotations are in this repository. The dataset is under its access agreement.
