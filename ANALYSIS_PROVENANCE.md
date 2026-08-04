# Analysis provenance

This record distinguishes development analyses from the specifications used
for the submitted primary, sensitivity, and confirmation results. It is
included for methodological transparency; superseded outputs are retained in
the research workspace but are not used in the submitted figures or claims.

## Development-to-primary changes

1. The synthetic generator's observation noise was fixed before real-data
   inference so that a deliberately high neural-only null-calibration threshold
   was attainable. The numerical thresholds were not changed.
2. Condition-by-phase and geometry-by-phase interactions replaced additive
   context terms that could not represent condition-specific trajectories.
3. MC_Maze condition and target fields were corrected to use the released
   multi-factor metadata, and neural and behavioral samples were rebinned on a
   shared absolute-time grid.
4. LINK replacement sources were restricted to other held-out trials with the
   same task condition.
5. Neural and measured-output histories were aligned to the same temporal
   boundary in the headline Neural Latents Benchmark analyses.
6. Nuisance predictions for outer-training trials were changed from in-sample
   predictions to whole-trial out-of-fold predictions.
7. Replacement trajectories were residualized against each source trial's own
   context, with context-distance scaling fitted on outer-training trials.
8. The primary estimator was made fully nested: preprocessing and nuisance
   penalty selection are repeated within every nuisance-training fold before
   generating held-fold residuals.
9. All headline results were rerun after the fully nested implementation was
   frozen. Earlier estimates are not used for inference.

## Prespecified sensitivity analyses

10. A quadratic geometry basis and training-fold-fitted random Fourier context
    features test sensitivity to context capacity.
11. Separate context and neural Ridge penalties test heterogeneous-block
    regularization.
12. Five nearest eligible sources, a random same-condition source, and
    within-condition permutation test whether replacement findings depend on a
    single matching rule.
13. Ten matched generator seeds per signal regime separate signal strength from
    random realization in synthetic calibration.
14. A 512-feature neural random-Fourier residual learner tests whether the
    principal patterns are specific to a linear neural mapping.
15. Released-unit RMSE, component errors, percentage MSE reduction, and a
    rule-selected held-out trajectory quantify practical magnitude.
16. Because the released LINK velocity lacks an upstream differentiation and
    filtering recipe, temporal-offset results are described as retrospective,
    not as proof of prospective or causal availability.

## Independent confirmation

17. Before confirmation outcomes were downloaded, a deterministic manifest
    selected ten additional center-out and ten additional random-target LINK
    sessions outside the development set.
18. The estimator, context specifications, split seed, and three confirmation
    criteria were fixed in writing before those outcomes were inspected. No
    selected session could be dropped or replaced based on its result.
19. Two additional neural random-feature map seeds were fixed before execution;
    all three seed-level results are reported without performance-based
    selection.

The confirmation criteria were: (i) at least 16 of 20 geometry-by-phase gains
positive, with positive task means for both center-out and random-target;
(ii) a lower combined mean after adding lag-matched measured-output history;
and (iii) correct-trial geometry-by-phase gain greater than replacement gain in
at least 16 of 20 sessions and in both task means. All three criteria were met.
