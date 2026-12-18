# Stock ranking with Ridge and LightGBM

A quantitative research case study on Numerai Classic v6.0, built in Python and run locally on Apple Silicon.

## Research question

Can a tree model rank future stock outcomes more accurately than a regularized linear model? I compared Ridge and LightGBM using 100 anonymized numerical features and the 60-weekday Jupiter target. Each mean CORR gives every scoring week equal weight.

## Validation design

- **Walk-forward development.** Seven annual folds from 2019 to September 2025, covering 351 scoring weeks and 2.32 million stock-date observations. Each fold used only earlier eligible training data. A strict 69-weekday gap accounted for the return horizon and an estimated label-availability buffer.
- **One-time 2026 holdout.** Two fixed models scored the same 254,513 observations across 36 weeks. The holdout was evaluated once using the predeclared procedure.

| Evaluation | Ridge mean CORR | LightGBM mean CORR | Weekly wins |
| --- | ---: | ---: | --- |
| Development, annual refits | +0.01031 | +0.01448 | LightGBM 232 / 351 |
| 2026 holdout, fixed fits | +0.01998 | +0.01283 | Ridge 26 / 36 |

![Ridge and LightGBM mean weekly CORR in development and on the 2026 holdout](figures/development-vs-holdout.png)

## What I learned

LightGBM led in five of seven development folds. Ridge led on the separate holdout. The two evaluations differ in time period and fitting schedule, so the comparison cannot isolate the cause of the reversal. Weekly 60-day targets also overlap, limiting the independence of the results.

![Annual mean CORR gap between LightGBM and Ridge across the development folds](figures/paired-development-folds.png)

I retained the 100-tree LightGBM as the development reference. Smaller trees raised mean CORR slightly, with a paired interval spanning zero. Shortening the training window and averaging Ridge with LightGBM lowered mean CORR. A two-horizon LightGBM blend qualified for a separate live trial based on development evidence. Its matched-fold mean neutral CORR was +0.01804 versus +0.01722 for the baseline recipe. The lower bound of the exploratory paired interval was close to zero.

## From research to a live trial

The workflow uses pinned inputs, experiment logs, and round-specific prediction validation. Numerai accepted zero-stake entries for the original model and the separate challenger. Live results are pending as of this write-up.

This public repository contains the case study and aggregate charts. [Numerai CORR definition](https://docs.numer.ai/numerai-tournament/scoring/correlation-corr)
