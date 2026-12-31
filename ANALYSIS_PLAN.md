# Plan for the corrected analysis (written 30 Dec 2026, before any result of the new networks was seen)
1. Same 974 patients and the same five patient folds as before.
2. For test fold k: networks are trained on folds k+2, k+3, k+4. Fold k+1 is never used for training of these networks. Fold k is never used for training, scaling, fitting or calibration.
3. Feature centre and spread come only from the three training folds.
4. Two networks per fold (seeds 1 and 2), same design and training settings as before; their event and sleep sums are averaged.
5. Fold k+1 is split at random by patient (seed 2030): 40 % fit the interval model, 60 % give the conformal quantiles.
6. Interval end points are set to at least zero before squaring. The safeguard at a new site is the smallest interval that contains both candidates.
7. The main results of the paper are these results, better or worse. The earlier results are kept only for comparison.
8. The other algorithms are trained on the same three folds with their own training-only scaling.
9. Athens: the frozen run stays the untouched test. The corrected networks are run there once as a second, no longer untouched, analysis.
10. (22:35, still before any result of the new networks) Accuracy tables use the plain network estimate, like every other algorithm; the centre of the interval is used only in the decision rules. The ridge step over 15 sensor subsets is fitted on the calibration fold only.

# Additions for R3 (written 31 Dec 2026, before these results were seen)
11. Patient-level calibration, same networks, folds, fit part and calibration part. Finite-sample ranks: lower floor((n+1)a/2), upper ceil((n+1)(1-a/2)).
    (a) One random failure drawn for each calibration patient and one for each test patient; 200 repetitions of the draw are averaged.
    (b) The largest and the smallest score of each calibration patient over all ten random failures; and over all draws of the five kinds of loss (with the loss part of the stricter level). Coverage is given per pattern and for all patterns of a patient at once.
    The published interval stays the main one whatever comes out.
12. Athens with matched predictors: the two networks of one fold with the interval calibrated on the estimates of the same two networks, five times, averaged; compared with the ten-network average.
13. Error found on 31 Dec while doing item 12: in sir_shift.py the quantiles of the stricter level with local nights were computed with the loss model of the two-part interval (s.ps) and applied with that of the stricter level (s.ps2). This disagrees with the method in the paper. Fixed for the frozen and the corrected networks. Only stricter level + local nights at Athens is affected.
