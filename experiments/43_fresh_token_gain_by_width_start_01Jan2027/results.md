# Experiment 43 • Fresh-token gain by width • 01-01-2027

**As of 01-01-2027.** The log-body-size trend predicts the four archived width means better on the full sample. **That advantage depends on the starts.** The constant predicts better after 3 of 4 seed-index deletions and 6 of 16 individual-start deletions. The slope stays positive in every planned deletion, but its paired interval includes zero. These results leave a size-dependent gain uncertain as an explanation for Experiment 41's common-shift pattern.

[Retrospective plan](PREREG.md) · [Reproduction](README.md#reproduce-offline) · [Computed summary](out/summary.json) · [Pinned Experiment 41 report](https://github.com/brando90/dark-matter/blob/75e51776fa4c49484aa6031bbaf0ae522fac35a2/experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/results.md)

## Matched gains at 480 steps

Gain is repeat minus fresh loss in reference nats. A positive gain means fresh tokens helped. Each pair shares the same step-160 model and optimizer state, and both arms finish the same 480-step schedule. The 16 matched differences come from the aggregate Experiment 41 receipt. The four widths are the only distinct size points. Each mean has four starts.

| Width | Body parameters (millions) | Mean gain | Paired SD | Paired SE | Pointwise paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 896 | 146.113 | 0.01511 | 0.01245 | 0.00623 | [−0.00471, 0.03492] |
| 960 | 179.712 | 0.01692 | 0.01210 | 0.00605 | [−0.00233, 0.03617] |
| 1024 | 218.104 | 0.01733 | 0.01321 | 0.00660 | [−0.00369, 0.03835] |
| 1088 | 261.607 | 0.02126 | 0.01063 | 0.00531 | [0.00435, 0.03818] |

SD is the sample standard deviation across matched gains. SE is the standard error of their mean. Each pointwise interval uses Student's t with three degrees of freedom, assuming independent, approximately normal gains at that width.

The constant fit is **0.01765 nats**, with a descriptive paired 95% bootstrap interval of **[0.01255, 0.02285]**. The equal-width line has intercept **0.01781 nats** at 200 million body parameters and slope **+0.00965 nats per unit of natural log body size**. The fitted change over the observed 1.79-fold size span is **+0.00562 nats**. The slope interval is **[−0.01331, +0.03261]**. Both bootstrap intervals use 20,000 resamples of whole pairs within fixed widths. They reflect start-level variation conditional on these widths, corpus and schedule. Four starts per width give limited information about sampling tails.

## Prediction when omitting a width

Each fold fits on 12 pairs across three widths and predicts the mean at the fourth. Signed errors are prediction minus observed mean.

| Omitted width | Constant prediction | Constant error | Log-size prediction | Log-size error |
|---:|---:|---:|---:|---:|
| 896 | 0.01850 | +0.00340 | 0.01396 | −0.00115 |
| 960 | 0.01790 | +0.00098 | 0.01672 | −0.00020 |
| 1024 | 0.01776 | +0.00044 | 0.01923 | +0.00191 |
| 1088 | 0.01645 | −0.00481 | 0.01857 | −0.00269 |

Root mean square error falls from **0.00299 to 0.00175 nats** across the four width means, a **41.6%** decrease. Both edge folds are extrapolations and improve. The 1024 interpolation fold gets worse. Against all 16 individual pairs, the error falls from **0.01093 to 0.01065 nats**, a **2.5%** decrease. A line removes some systematic mean error while most individual variation remains. The folds reuse the original outcomes and overlap in their training widths, so their score difference is a descriptive comparison.

## Sensitivity to starts and unequal noise

The original analysis reported deletion slopes only. The 01-01-2027 correction completes the planned joint check by repeating all four prediction folds after each deletion. Each fit weights the retained width means equally, including when only one width loses a start. Root mean square error (RMSE) across the four omitted width means is in reference nats. Slopes are in reference nats per unit of natural log body size.

**One seed index removed at all four widths.** Each row retains 12 matched pairs. An index labels different training seeds at different widths. The positive slope and lower prediction error occur together only after removing index 3. Removing index 2 leaves a positive slope but raises the log-size error 84.2% above the constant.

| Width affected | Seed index removed | Equal-width slope | Constant RMSE | Log-size RMSE | Lower error |
|---:|---:|---:|---:|---:|---|
| All four | 0 | +0.005826 | 0.003344 | 0.003843 | Constant |
| All four | 1 | +0.011029 | 0.004461 | 0.005926 | Constant |
| All four | 2 | +0.004910 | 0.006432 | 0.011846 | Constant |
| All four | 3 | +0.016842 | 0.006067 | 0.004757 | Log-size |

**One matched start removed at one width.** Each row retains 15 matched pairs. The joint pattern survives 10 of 16 deletions. Both slope extremes occur at width 896. The deletion samples overlap and the counts summarize sensitivity to start selection. They do not estimate the probability of success on a new sample.

| Width affected | Seed index removed | Equal-width slope | Constant RMSE | Log-size RMSE | Lower error |
|---:|---:|---:|---:|---:|---|
| 896 | 0 | +0.004940 | 0.002275 | 0.003363 | Constant |
| 960 | 0 | +0.010705 | 0.003464 | 0.002978 | Log-size |
| 1024 | 0 | +0.011980 | 0.003711 | 0.001869 | Log-size |
| 1088 | 0 | +0.007156 | 0.002139 | 0.000739 | Log-size |
| 896 | 1 | +0.017138 | 0.005217 | 0.002384 | Log-size |
| 960 | 1 | +0.009024 | 0.002947 | 0.001797 | Log-size |
| 1024 | 1 | +0.010334 | 0.003020 | 0.000752 | Log-size |
| 1088 | 1 | +0.003489 | 0.001193 | 0.001218 | Constant |
| 896 | 2 | +0.003437 | 0.002284 | 0.003944 | Constant |
| 960 | 2 | +0.011637 | 0.004167 | 0.004513 | Constant |
| 1024 | 2 | +0.006280 | 0.004841 | 0.006879 | Constant |
| 1088 | 2 | +0.012512 | 0.004029 | 0.003014 | Log-size |
| 896 | 3 | +0.013092 | 0.003936 | 0.001367 | Log-size |
| 960 | 3 | +0.007242 | 0.003753 | 0.004297 | Constant |
| 1024 | 3 | +0.010013 | 0.002987 | 0.001212 | Log-size |
| 1088 | 3 | +0.015450 | 0.005117 | 0.004333 | Log-size |

The observed largest-to-smallest paired sample variance ratio is **1.54**. For the equal-width slope, the pooled-noise plug-in SE is **0.01397**, and the width-specific plug-in SE is **0.01351 nats per natural-log unit**, with approximately **7.28** Welch–Satterthwaite degrees of freedom. The width-specific SE is slightly smaller in this sample because the highest width has the smallest paired variance and carries substantial slope leverage.

Inverse-variance weighting assigns the four widths **23.1%, 24.5%, 20.6% and 31.8%** of the full fit. The constant becomes **0.01796 nats**, and the slope becomes **+0.01010**. Re-estimating the weights within each training fold gives width-mean error **0.00315 to 0.00174 nats** and individual-pair error **0.01097 to 0.01065 nats** for constant versus log-size. The same three widths improve. Each variance estimate has only three degrees of freedom, so these weights are a sensitivity check. The data give limited evidence about how noise varies across widths and whether the common-shift symmetry and independence assumptions hold.

## Scope of the result

The wider recipes also change depth, batch size, tokens seen and peak learning rate. The size-linked trend can describe the archived outcomes, while an isolated effect of body size, generalization to another corpus or schedule, and predictive performance at newly measured widths remain unmeasured. The 480-step continuation comparison gives evidence about this recipe and horizon. A confirmatory size-dependent claim requires independent matched observations under a design that separates size from those recipe changes.

Experiment 41's registered **±0.030-reference-nat** decision remains supported under its registered assumptions for this schedule. The original report gives the fresh-minus-repeat mean as −0.01765 nats with an exact equivalence p-value of 0.00042725. The exploratory slope and widthwise intervals carry no new equivalence verdict. The separate Experiment 41 counting-control failure also stands.

## Implementation verification

Python 3.11.6 passed **15/15 deterministic synthetic tests** covering sign, pair order, incomplete and invalid inputs, known slopes, full-width exclusion, unequal-noise weighting, deletions and bootstrap replay. Both the local Git and standard-input receipt paths reproduced the same JSON. An independent decimal calculation matched all 34 checked width means, coefficients, fold predictions and error summaries. A separate 50-digit decimal calculation on the pinned gains reproduced all 20 deletion slopes and 40 deletion RMSEs to within 5 × 10⁻¹³.

**TLDR-end:** [dark-matter: Wave 6] The 480-step log-size model predicts the four width means better with all 16 pairs included. The advantage reverses in 3 of 4 seed-index deletions and 6 of 16 individual deletions.
