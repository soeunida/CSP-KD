## 3g. Every verdict, re-decided against a measured noise floor

The floor used until now was the spread across arms *inside* one run. Re-running one configuration unchanged moved `unpruned` by 2.00 points on imdb — an arm that never touches a subset — so that floor was measuring the wrong thing. M0 repeats one configuration with only the training nondeterminism varied:

| dataset | repeats | arms | SD across repeats | worst-case range |
|---|---:|---:|---:|---:|
| amazon | 3 | 8 | 1.03 | 3.47 |
| imdb | 3 | 8 | 1.50 | 4.40 |
| newsgroups | 3 | 8 | 0.78 | 3.44 |

Every contrast in this report is now re-decided at both. `survives SD` means the difference exceeds the typical repeat spread; `survives range` means it exceeds the worst gap two identical runs actually showed, which is the bar a single-seed claim has to clear.

**set-level selection**

| contrast | dataset | r | seed | Δ | old floor | new verdict |
|---|---|---:|---:|---:|---:|---|
| set-level oracle beats sentence-independent scoring | amazon | 0.5 | 123 | -1.87 | 1.78 | does not survive |
| the learned set selector beats reading everything | amazon | 0.5 | 123 | -3.47 | 1.78 | does not survive |
| evidence beats the draft's centrality rule | amazon | 0.5 | 123 | +2.93 | 1.78 | survives SD only |
| set-level oracle beats sentence-independent scoring | amazon | 0.5 | 42 | +0.80 | 2.19 | does not survive |
| the learned set selector beats reading everything | amazon | 0.5 | 42 | -4.27 | 2.19 | does not survive |
| evidence beats the draft's centrality rule | amazon | 0.5 | 42 | +3.73 | 2.19 | **survives range** |
| set-level oracle beats sentence-independent scoring | amazon | 0.5 | 456 | -1.60 | 3.06 | does not survive |
| the learned set selector beats reading everything | amazon | 0.5 | 456 | -5.07 | 3.06 | does not survive |
| evidence beats the draft's centrality rule | amazon | 0.5 | 456 | +8.53 | 3.06 | **survives range** |
| set-level oracle beats sentence-independent scoring | imdb | 0.5 | 123 | -0.80 | 2.67 | does not survive |
| the learned set selector beats reading everything | imdb | 0.5 | 123 | -2.40 | 2.67 | does not survive |
| evidence beats the draft's centrality rule | imdb | 0.5 | 123 | +6.40 | 2.67 | **survives range** |
| set-level oracle beats sentence-independent scoring | imdb | 0.5 | 42 | -3.20 | 2.01 | does not survive |
| the learned set selector beats reading everything | imdb | 0.5 | 42 | -0.80 | 2.01 | does not survive |
| evidence beats the draft's centrality rule | imdb | 0.5 | 42 | +6.80 | 2.01 | **survives range** |
| set-level oracle beats sentence-independent scoring | newsgroups | 0.5 | 42 | +0.14 | 2.34 | does not survive |
| the learned set selector beats reading everything | newsgroups | 0.5 | 42 | -3.71 | 2.34 | does not survive |
| evidence beats the draft's centrality rule | newsgroups | 0.5 | 42 | +5.78 | 2.34 | **survives range** |

**counterfactual target**

| contrast | dataset | r | seed | Δ | old floor | new verdict |
|---|---|---:|---:|---:|---:|---|
| counterfactual LOO target beats the evidence score | amazon | 0.25 | 42 | -2.13 | 2.84 | does not survive |
| any selection beats reading everything | amazon | 0.25 | 42 | +2.13 | 2.84 | survives SD only |
| counterfactual LOO target beats the evidence score | imdb | 0.25 | 42 | -1.60 | 4.84 | does not survive |
| any selection beats reading everything | imdb | 0.25 | 42 | +2.80 | 4.84 | survives SD only |
| counterfactual LOO target beats the evidence score | imdb | 0.5 | 42 | -0.40 | 3.52 | does not survive |
| any selection beats reading everything | imdb | 0.5 | 42 | +1.20 | 3.52 | does not survive |
| counterfactual LOO target beats the evidence score | newsgroups | 0.25 | 42 | -2.34 | 5.50 | does not survive |
| any selection beats reading everything | newsgroups | 0.25 | 42 | +0.28 | 5.50 | does not survive |

**evidence selector**

| contrast | dataset | r | seed | Δ | old floor | new verdict |
|---|---|---:|---:|---:|---:|---|
| distilled evidence head matches the teacher-scored oracle | amazon | 0.5 | 42 | -4.27 | 1.84 | does not survive |
| evidence selection beats centrality | amazon | 0.5 | 42 | +4.80 | 1.84 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.5 | 42 | +1.07 | 1.84 | survives SD only |
| centrality pruning is no worse than reading everything | amazon | 0.5 | 42 | -1.60 | 1.84 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.5 | 42 | -4.53 | 1.89 | does not survive |
| evidence selection beats centrality | amazon | 0.5 | 42 | +5.07 | 1.89 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.5 | 42 | +0.53 | 1.89 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.5 | 42 | -2.40 | 1.89 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.5 | 42 | -4.27 | 2.20 | does not survive |
| evidence selection beats centrality | amazon | 0.5 | 42 | +6.13 | 2.20 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.5 | 42 | +0.27 | 2.20 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.5 | 42 | -3.73 | 2.20 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.5 | 123 | -2.13 | 1.78 | does not survive |
| evidence selection beats centrality | amazon | 0.5 | 123 | +2.67 | 1.78 | survives SD only |
| centrality beats random at a matched budget | amazon | 0.5 | 123 | +2.67 | 1.78 | survives SD only |
| centrality pruning is no worse than reading everything | amazon | 0.5 | 123 | -0.80 | 1.78 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.5 | 42 | -4.27 | 1.88 | does not survive |
| evidence selection beats centrality | amazon | 0.5 | 42 | +4.80 | 1.88 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.5 | 42 | +1.07 | 1.88 | survives SD only |
| centrality pruning is no worse than reading everything | amazon | 0.5 | 42 | -1.60 | 1.88 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.5 | 456 | -5.07 | 2.49 | does not survive |
| evidence selection beats centrality | amazon | 0.5 | 456 | +6.93 | 2.49 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.5 | 456 | -2.93 | 2.49 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.5 | 456 | -5.33 | 2.49 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.7 | 42 | -4.00 | 1.30 | does not survive |
| evidence selection beats centrality | amazon | 0.7 | 42 | +3.20 | 1.30 | survives SD only |
| centrality beats random at a matched budget | amazon | 0.7 | 42 | +0.27 | 1.30 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.7 | 42 | -0.80 | 1.30 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.7 | 42 | -4.27 | 1.46 | does not survive |
| evidence selection beats centrality | amazon | 0.7 | 42 | +3.47 | 1.46 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.7 | 42 | +0.27 | 1.46 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.7 | 42 | -1.07 | 1.46 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.7 | 42 | -3.47 | 1.35 | does not survive |
| evidence selection beats centrality | amazon | 0.7 | 42 | +3.47 | 1.35 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.7 | 42 | +0.27 | 1.35 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.7 | 42 | -0.27 | 1.35 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.7 | 123 | -0.53 | 0.74 | does not survive |
| evidence selection beats centrality | amazon | 0.7 | 123 | +0.27 | 0.74 | does not survive |
| centrality beats random at a matched budget | amazon | 0.7 | 123 | +1.60 | 0.74 | survives SD only |
| centrality pruning is no worse than reading everything | amazon | 0.7 | 123 | -0.53 | 0.74 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.7 | 42 | -4.00 | 1.48 | does not survive |
| evidence selection beats centrality | amazon | 0.7 | 42 | +4.00 | 1.48 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.7 | 42 | -0.27 | 1.48 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.7 | 42 | -0.80 | 1.48 | does not survive |
| distilled evidence head matches the teacher-scored oracle | amazon | 0.7 | 456 | -4.27 | 1.69 | does not survive |
| evidence selection beats centrality | amazon | 0.7 | 456 | +4.00 | 1.69 | **survives range** |
| centrality beats random at a matched budget | amazon | 0.7 | 456 | -0.80 | 1.69 | does not survive |
| centrality pruning is no worse than reading everything | amazon | 0.7 | 456 | -1.87 | 1.69 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 123 | -3.20 | 2.76 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 123 | +6.40 | 2.76 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 123 | +1.60 | 2.76 | survives SD only |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 123 | -3.20 | 2.76 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 42 | -2.00 | 2.15 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 42 | +6.80 | 2.15 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 42 | -4.00 | 2.15 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 42 | -5.20 | 2.15 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 456 | -5.20 | 2.05 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 456 | +6.00 | 2.05 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 456 | -0.40 | 2.05 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 456 | -3.60 | 2.05 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 42 | -1.60 | 1.89 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 42 | +5.60 | 1.89 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 42 | -3.60 | 1.89 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 42 | -4.00 | 1.89 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 42 | -3.20 | 2.40 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 42 | +7.20 | 2.40 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 42 | -4.40 | 2.40 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 42 | -4.00 | 2.40 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 42 | -3.20 | 1.96 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 42 | +5.60 | 1.96 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 42 | -3.20 | 1.96 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 42 | -3.20 | 1.96 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 42 | -1.20 | 2.57 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 42 | +7.20 | 2.57 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 42 | -4.00 | 2.57 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 42 | -3.60 | 2.57 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 123 | -4.00 | 2.88 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 123 | +6.80 | 2.88 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 123 | -0.40 | 2.88 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 123 | -4.00 | 2.88 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 42 | -2.80 | 2.22 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 42 | +6.80 | 2.22 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 42 | -2.80 | 2.22 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 42 | -4.40 | 2.22 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.5 | 456 | -4.40 | 1.81 | does not survive |
| evidence selection beats centrality | imdb | 0.5 | 456 | +5.60 | 1.81 | **survives range** |
| centrality beats random at a matched budget | imdb | 0.5 | 456 | -0.80 | 1.81 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.5 | 456 | -3.20 | 1.81 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.7 | 42 | -1.20 | 1.13 | does not survive |
| evidence selection beats centrality | imdb | 0.7 | 42 | +1.60 | 1.13 | survives SD only |
| centrality beats random at a matched budget | imdb | 0.7 | 42 | +1.60 | 1.13 | survives SD only |
| centrality pruning is no worse than reading everything | imdb | 0.7 | 42 | +0.00 | 1.13 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.7 | 42 | -0.40 | 1.03 | does not survive |
| evidence selection beats centrality | imdb | 0.7 | 42 | +1.20 | 1.03 | does not survive *(previously passed)* |
| centrality beats random at a matched budget | imdb | 0.7 | 42 | +2.00 | 1.03 | survives SD only |
| centrality pruning is no worse than reading everything | imdb | 0.7 | 42 | -0.40 | 1.03 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.7 | 42 | -1.60 | 1.07 | does not survive |
| evidence selection beats centrality | imdb | 0.7 | 42 | +2.00 | 1.07 | survives SD only |
| centrality beats random at a matched budget | imdb | 0.7 | 42 | +1.60 | 1.07 | survives SD only |
| centrality pruning is no worse than reading everything | imdb | 0.7 | 42 | -0.80 | 1.07 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.7 | 123 | -2.40 | 1.75 | does not survive |
| evidence selection beats centrality | imdb | 0.7 | 123 | +3.60 | 1.75 | survives SD only |
| centrality beats random at a matched budget | imdb | 0.7 | 123 | +1.20 | 1.75 | does not survive |
| centrality pruning is no worse than reading everything | imdb | 0.7 | 123 | +0.00 | 1.75 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.7 | 42 | -2.80 | 1.18 | does not survive |
| evidence selection beats centrality | imdb | 0.7 | 42 | +0.80 | 1.18 | does not survive |
| centrality beats random at a matched budget | imdb | 0.7 | 42 | +2.00 | 1.18 | survives SD only |
| centrality pruning is no worse than reading everything | imdb | 0.7 | 42 | -1.20 | 1.18 | does not survive |
| distilled evidence head matches the teacher-scored oracle | imdb | 0.7 | 456 | -1.20 | 1.07 | does not survive |
| evidence selection beats centrality | imdb | 0.7 | 456 | +1.60 | 1.07 | survives SD only |
| centrality beats random at a matched budget | imdb | 0.7 | 456 | +2.00 | 1.07 | survives SD only |
| centrality pruning is no worse than reading everything | imdb | 0.7 | 456 | -0.40 | 1.07 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.5 | 42 | -0.69 | 2.73 | does not survive |
| evidence selection beats centrality | newsgroups | 0.5 | 42 | +5.64 | 2.73 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.5 | 42 | +1.10 | 2.73 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.5 | 42 | -5.50 | 2.73 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.5 | 42 | +0.00 | 2.99 | does not survive |
| evidence selection beats centrality | newsgroups | 0.5 | 42 | +6.46 | 2.99 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.5 | 42 | +0.14 | 2.99 | does not survive |
| centrality pruning is no worse than reading everything | newsgroups | 0.5 | 42 | -6.60 | 2.99 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.5 | 42 | -0.69 | 2.73 | does not survive |
| evidence selection beats centrality | newsgroups | 0.5 | 42 | +5.64 | 2.73 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.5 | 42 | +1.10 | 2.73 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.5 | 42 | -5.50 | 2.73 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.5 | 123 | -2.46 | 3.57 | does not survive |
| evidence selection beats centrality | newsgroups | 0.5 | 123 | +8.20 | 3.57 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.5 | 123 | +1.23 | 3.57 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.5 | 123 | -7.65 | 3.57 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.5 | 42 | -0.41 | 2.71 | does not survive |
| evidence selection beats centrality | newsgroups | 0.5 | 42 | +6.05 | 2.71 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.5 | 42 | +0.83 | 2.71 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.5 | 42 | -6.05 | 2.71 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.5 | 456 | -0.69 | 3.38 | does not survive |
| evidence selection beats centrality | newsgroups | 0.5 | 456 | +7.42 | 3.38 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.5 | 456 | +1.24 | 3.38 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.5 | 456 | -7.14 | 3.38 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.7 | 42 | -0.69 | 1.96 | does not survive |
| evidence selection beats centrality | newsgroups | 0.7 | 42 | +4.26 | 1.96 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.7 | 42 | +0.96 | 1.96 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.7 | 42 | -2.89 | 1.96 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.7 | 42 | -0.41 | 1.65 | does not survive |
| evidence selection beats centrality | newsgroups | 0.7 | 42 | +3.44 | 1.65 | survives SD only |
| centrality beats random at a matched budget | newsgroups | 0.7 | 42 | +0.69 | 1.65 | does not survive |
| centrality pruning is no worse than reading everything | newsgroups | 0.7 | 42 | -3.03 | 1.65 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.7 | 42 | -0.55 | 1.65 | does not survive |
| evidence selection beats centrality | newsgroups | 0.7 | 42 | +3.30 | 1.65 | survives SD only |
| centrality beats random at a matched budget | newsgroups | 0.7 | 42 | +0.83 | 1.65 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.7 | 42 | -3.03 | 1.65 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.7 | 123 | -1.23 | 2.37 | does not survive |
| evidence selection beats centrality | newsgroups | 0.7 | 123 | +5.60 | 2.37 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.7 | 123 | +0.68 | 2.37 | does not survive |
| centrality pruning is no worse than reading everything | newsgroups | 0.7 | 123 | -4.10 | 2.37 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.7 | 42 | +0.41 | 1.90 | does not survive |
| evidence selection beats centrality | newsgroups | 0.7 | 42 | +3.85 | 1.90 | **survives range** |
| centrality beats random at a matched budget | newsgroups | 0.7 | 42 | +0.96 | 1.90 | survives SD only |
| centrality pruning is no worse than reading everything | newsgroups | 0.7 | 42 | -3.16 | 1.90 | does not survive |
| distilled evidence head matches the teacher-scored oracle | newsgroups | 0.7 | 456 | -0.82 | 2.44 | does not survive |
| evidence selection beats centrality | newsgroups | 0.7 | 456 | +3.02 | 2.44 | survives SD only |
| centrality beats random at a matched budget | newsgroups | 0.7 | 456 | +3.98 | 2.44 | **survives range** |
| centrality pruning is no worse than reading everything | newsgroups | 0.7 | 456 | -2.75 | 2.44 | does not survive |

**set-selector diagnosis**

| contrast | dataset | r | seed | Δ | old floor | new verdict |
|---|---|---:|---:|---:|---:|---|
| learned selector fails by stopping at the wrong count | amazon | 0.5 | 42 | +0.00 | 2.79 | does not survive |
| a learnable STOP action fixes it | amazon | 0.5 | 42 | -2.40 | 2.79 | does not survive |
| handing over the first oracle pick fixes it | amazon | 0.5 | 42 | +4.00 | 2.79 | **survives range** |
| learned selector fails by stopping at the wrong count | imdb | 0.5 | 42 | -3.60 | 3.42 | does not survive |
| a learnable STOP action fixes it | imdb | 0.5 | 42 | -6.00 | 3.42 | does not survive |
| handing over the first oracle pick fixes it | imdb | 0.5 | 42 | +2.40 | 3.42 | survives SD only |
| learned selector fails by stopping at the wrong count | newsgroups | 0.5 | 42 | -1.93 | 2.26 | does not survive |
| a learnable STOP action fixes it | newsgroups | 0.5 | 42 | -2.06 | 2.26 | does not survive |
| handing over the first oracle pick fixes it | newsgroups | 0.5 | 42 | +3.30 | 2.26 | survives SD only |

**SIKD / multiview**

| contrast | dataset | r | seed | Δ | old floor | new verdict |
|---|---|---:|---:|---:|---:|---|
| subset-consistency beats the single-view baseline | amazon | 0.15 | 42 | -0.80 | 0.94 | does not survive |
| subset-consistency beats the two-view control | amazon | 0.15 | 42 | +0.27 | 0.94 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.15 | 42 | +0.00 | 0.94 | does not survive |
| multiview needs the views to differ | amazon | 0.15 | 42 | -1.60 | 0.94 | does not survive |
| resampling views each epoch is a free win | amazon | 0.15 | 42 | +0.53 | 0.94 | does not survive |
| subset-consistency beats the single-view baseline | amazon | 0.3 | 123 | -0.53 | 0.71 | does not survive |
| subset-consistency beats the two-view control | amazon | 0.3 | 123 | -1.33 | 0.71 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.3 | 123 | -0.80 | 0.71 | does not survive |
| multiview needs the views to differ | amazon | 0.3 | 123 | +1.33 | 0.71 | survives SD only |
| resampling views each epoch is a free win | amazon | 0.3 | 123 | +0.80 | 0.71 | does not survive *(previously passed)* |
| subset-consistency beats the single-view baseline | amazon | 0.3 | 42 | +3.20 | 1.15 | survives SD only |
| subset-consistency beats the two-view control | amazon | 0.3 | 42 | +0.53 | 1.15 | does not survive |
| subset-consistency beats the single-view baseline | amazon | 0.3 | 42 | +1.07 | 0.68 | survives SD only |
| subset-consistency beats the two-view control | amazon | 0.3 | 42 | -0.27 | 0.68 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.3 | 42 | +0.27 | 0.68 | does not survive |
| multiview needs the views to differ | amazon | 0.3 | 42 | +0.53 | 0.68 | does not survive |
| resampling views each epoch is a free win | amazon | 0.3 | 42 | +0.27 | 0.68 | does not survive |
| subset-consistency beats the single-view baseline | amazon | 0.3 | 42 | -1.60 | 0.62 | does not survive |
| subset-consistency beats the two-view control | amazon | 0.3 | 42 | -0.27 | 0.62 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.3 | 42 | -0.80 | 0.62 | does not survive |
| multiview needs the views to differ | amazon | 0.3 | 42 | -0.53 | 0.62 | does not survive |
| resampling views each epoch is a free win | amazon | 0.3 | 42 | +0.27 | 0.62 | does not survive |
| subset-consistency beats the single-view baseline | amazon | 0.3 | 42 | +2.13 | 0.63 | survives SD only |
| subset-consistency beats the two-view control | amazon | 0.3 | 42 | +0.27 | 0.63 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.3 | 42 | +0.80 | 0.63 | does not survive *(previously passed)* |
| multiview needs the views to differ | amazon | 0.3 | 42 | +0.80 | 0.63 | does not survive *(previously passed)* |
| resampling views each epoch is a free win | amazon | 0.3 | 42 | +1.07 | 0.63 | survives SD only |
| subset-consistency beats the single-view baseline | amazon | 0.3 | 42 | +1.87 | 0.90 | survives SD only |
| subset-consistency beats the two-view control | amazon | 0.3 | 42 | +0.27 | 0.90 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.3 | 42 | +0.53 | 0.90 | does not survive |
| multiview needs the views to differ | amazon | 0.3 | 42 | +0.80 | 0.90 | does not survive |
| resampling views each epoch is a free win | amazon | 0.3 | 42 | -1.07 | 0.90 | does not survive |
| subset-consistency beats the single-view baseline | amazon | 0.3 | 456 | +1.87 | 1.07 | survives SD only |
| subset-consistency beats the two-view control | amazon | 0.3 | 456 | -0.53 | 1.07 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.3 | 456 | -0.27 | 1.07 | does not survive |
| multiview needs the views to differ | amazon | 0.3 | 456 | +0.00 | 1.07 | does not survive |
| resampling views each epoch is a free win | amazon | 0.3 | 456 | +3.47 | 1.07 | survives SD only |
| subset-consistency beats the single-view baseline | amazon | 0.5 | 42 | +1.60 | 1.03 | survives SD only |
| subset-consistency beats the two-view control | amazon | 0.5 | 42 | -0.53 | 1.03 | does not survive |
| multiview beats a compute-matched baseline | amazon | 0.5 | 42 | +2.40 | 1.03 | survives SD only |
| multiview needs the views to differ | amazon | 0.5 | 42 | +3.47 | 1.03 | **survives range** |
| resampling views each epoch is a free win | amazon | 0.5 | 42 | +1.07 | 1.03 | survives SD only |
| subset-consistency beats the single-view baseline | dbpedia | 0.3 | 42 | -1.33 | 0.52 | does not survive |
| subset-consistency beats the two-view control | dbpedia | 0.3 | 42 | +0.00 | 0.52 | does not survive |
| multiview beats a compute-matched baseline | dbpedia | 0.3 | 42 | -0.27 | 0.52 | does not survive |
| multiview needs the views to differ | dbpedia | 0.3 | 42 | -1.07 | 0.52 | does not survive |
| resampling views each epoch is a free win | dbpedia | 0.3 | 42 | -0.53 | 0.52 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.15 | 42 | +1.60 | 0.87 | survives SD only |
| subset-consistency beats the two-view control | imdb | 0.15 | 42 | +0.40 | 0.87 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.15 | 42 | -0.40 | 0.87 | does not survive |
| multiview needs the views to differ | imdb | 0.15 | 42 | +1.20 | 0.87 | does not survive *(previously passed)* |
| resampling views each epoch is a free win | imdb | 0.15 | 42 | +0.00 | 0.87 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 123 | +1.60 | 1.09 | survives SD only |
| subset-consistency beats the two-view control | imdb | 0.3 | 123 | +0.40 | 1.09 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.3 | 123 | +2.00 | 1.09 | survives SD only |
| multiview needs the views to differ | imdb | 0.3 | 123 | -0.80 | 1.09 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 123 | -0.40 | 1.09 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | +1.60 | 0.65 | survives SD only |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | +0.00 | 0.65 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | +0.40 | 1.23 | does not survive |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | +0.40 | 1.23 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.3 | 42 | +0.80 | 1.23 | does not survive |
| multiview needs the views to differ | imdb | 0.3 | 42 | -0.40 | 1.23 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 42 | +0.00 | 1.23 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | +0.40 | 1.09 | does not survive |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | +1.20 | 1.09 | does not survive *(previously passed)* |
| multiview beats a compute-matched baseline | imdb | 0.3 | 42 | +1.60 | 1.09 | survives SD only |
| multiview needs the views to differ | imdb | 0.3 | 42 | -0.80 | 1.09 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 42 | -0.40 | 1.09 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | +3.60 | 1.37 | survives SD only |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | +0.40 | 1.37 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.3 | 42 | +2.40 | 1.37 | survives SD only |
| multiview needs the views to differ | imdb | 0.3 | 42 | +0.00 | 1.37 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 42 | +1.20 | 1.37 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | -0.40 | 1.29 | does not survive |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | -0.80 | 1.29 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.3 | 42 | -1.60 | 1.29 | does not survive |
| multiview needs the views to differ | imdb | 0.3 | 42 | -2.40 | 1.29 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 42 | +2.80 | 1.29 | survives SD only |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | +1.20 | 0.87 | does not survive *(previously passed)* |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | +2.40 | 0.87 | survives SD only |
| multiview beats a compute-matched baseline | imdb | 0.3 | 42 | -1.20 | 0.87 | does not survive |
| multiview needs the views to differ | imdb | 0.3 | 42 | +0.00 | 0.87 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 42 | +0.00 | 0.87 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | +2.40 | 1.37 | survives SD only |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | +4.00 | 1.37 | survives SD only |
| multiview beats a compute-matched baseline | imdb | 0.3 | 42 | -1.20 | 1.37 | does not survive |
| multiview needs the views to differ | imdb | 0.3 | 42 | -2.80 | 1.37 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 42 | -0.40 | 1.37 | does not survive |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 42 | +3.20 | 1.41 | survives SD only |
| subset-consistency beats the two-view control | imdb | 0.3 | 42 | -0.40 | 1.41 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.3 | 42 | +1.20 | 1.41 | does not survive |
| multiview needs the views to differ | imdb | 0.3 | 42 | +1.60 | 1.41 | survives SD only |
| resampling views each epoch is a free win | imdb | 0.3 | 42 | +2.80 | 1.41 | survives SD only |
| subset-consistency beats the single-view baseline | imdb | 0.3 | 456 | +0.00 | 1.21 | does not survive |
| subset-consistency beats the two-view control | imdb | 0.3 | 456 | -0.80 | 1.21 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.3 | 456 | +2.80 | 1.21 | survives SD only |
| multiview needs the views to differ | imdb | 0.3 | 456 | +0.40 | 1.21 | does not survive |
| resampling views each epoch is a free win | imdb | 0.3 | 456 | +2.40 | 1.21 | survives SD only |
| subset-consistency beats the single-view baseline | imdb | 0.5 | 42 | +0.80 | 0.93 | does not survive |
| subset-consistency beats the two-view control | imdb | 0.5 | 42 | +0.80 | 0.93 | does not survive |
| multiview beats a compute-matched baseline | imdb | 0.5 | 42 | -2.40 | 0.93 | does not survive |
| multiview needs the views to differ | imdb | 0.5 | 42 | +0.00 | 0.93 | does not survive |
| resampling views each epoch is a free win | imdb | 0.5 | 42 | +0.80 | 0.93 | does not survive |
| subset-consistency beats the single-view baseline | newsgroups | 0.15 | 42 | +0.69 | 0.69 | does not survive |
| subset-consistency beats the two-view control | newsgroups | 0.15 | 42 | -0.14 | 0.69 | does not survive |
| multiview beats a compute-matched baseline | newsgroups | 0.15 | 42 | +0.96 | 0.69 | survives SD only |
| multiview needs the views to differ | newsgroups | 0.15 | 42 | +0.83 | 0.69 | survives SD only |
| resampling views each epoch is a free win | newsgroups | 0.15 | 42 | -1.10 | 0.69 | does not survive |
| subset-consistency beats the single-view baseline | newsgroups | 0.3 | 123 | +1.37 | 0.75 | survives SD only |
| subset-consistency beats the two-view control | newsgroups | 0.3 | 123 | -0.55 | 0.75 | does not survive |
| multiview beats a compute-matched baseline | newsgroups | 0.3 | 123 | -0.68 | 0.75 | does not survive |
| multiview needs the views to differ | newsgroups | 0.3 | 123 | +1.23 | 0.75 | survives SD only |
| resampling views each epoch is a free win | newsgroups | 0.3 | 123 | +0.68 | 0.75 | does not survive |
| subset-consistency beats the single-view baseline | newsgroups | 0.3 | 42 | -0.83 | 0.64 | does not survive |
| subset-consistency beats the two-view control | newsgroups | 0.3 | 42 | -0.41 | 0.64 | does not survive |
| multiview beats a compute-matched baseline | newsgroups | 0.3 | 42 | +1.24 | 0.64 | survives SD only |
| multiview needs the views to differ | newsgroups | 0.3 | 42 | -0.83 | 0.64 | does not survive |
| resampling views each epoch is a free win | newsgroups | 0.3 | 42 | -0.96 | 0.64 | does not survive |
| subset-consistency beats the single-view baseline | newsgroups | 0.3 | 42 | +2.34 | 0.89 | survives SD only |
| subset-consistency beats the two-view control | newsgroups | 0.3 | 42 | +0.41 | 0.89 | does not survive |
| multiview beats a compute-matched baseline | newsgroups | 0.3 | 42 | +1.51 | 0.89 | survives SD only |
| multiview needs the views to differ | newsgroups | 0.3 | 42 | +1.10 | 0.89 | survives SD only |
| resampling views each epoch is a free win | newsgroups | 0.3 | 42 | +1.38 | 0.89 | survives SD only |
| subset-consistency beats the single-view baseline | newsgroups | 0.3 | 42 | +0.69 | 0.89 | does not survive |
| subset-consistency beats the two-view control | newsgroups | 0.3 | 42 | -0.55 | 0.89 | does not survive |
| multiview beats a compute-matched baseline | newsgroups | 0.3 | 42 | -0.83 | 0.89 | does not survive |
| multiview needs the views to differ | newsgroups | 0.3 | 42 | +0.83 | 0.89 | survives SD only |
| resampling views each epoch is a free win | newsgroups | 0.3 | 42 | -1.24 | 0.89 | does not survive |
| subset-consistency beats the single-view baseline | newsgroups | 0.3 | 42 | +2.75 | 0.86 | survives SD only |
| subset-consistency beats the two-view control | newsgroups | 0.3 | 42 | +0.28 | 0.86 | does not survive |
| multiview beats a compute-matched baseline | newsgroups | 0.3 | 42 | +0.96 | 0.86 | survives SD only |
| multiview needs the views to differ | newsgroups | 0.3 | 42 | +0.83 | 0.86 | survives SD only |
| resampling views each epoch is a free win | newsgroups | 0.3 | 42 | +0.96 | 0.86 | survives SD only |
| subset-consistency beats the single-view baseline | newsgroups | 0.3 | 456 | +0.55 | 0.51 | does not survive *(previously passed)* |
| subset-consistency beats the two-view control | newsgroups | 0.3 | 456 | +0.00 | 0.51 | does not survive |
| multiview beats a compute-matched baseline | newsgroups | 0.3 | 456 | +0.00 | 0.51 | does not survive |
| multiview needs the views to differ | newsgroups | 0.3 | 456 | -0.55 | 0.51 | does not survive |
| resampling views each epoch is a free win | newsgroups | 0.3 | 456 | +0.82 | 0.51 | survives SD only |
| subset-consistency beats the single-view baseline | newsgroups | 0.5 | 42 | +2.89 | 1.15 | survives SD only |
| subset-consistency beats the two-view control | newsgroups | 0.5 | 42 | +0.83 | 1.15 | survives SD only |
| multiview beats a compute-matched baseline | newsgroups | 0.5 | 42 | +2.06 | 1.15 | survives SD only |
| multiview needs the views to differ | newsgroups | 0.5 | 42 | +1.24 | 1.15 | survives SD only |
| resampling views each epoch is a free win | newsgroups | 0.5 | 42 | +0.14 | 1.15 | does not survive |
| subset-consistency beats the single-view baseline | yahoo | 0.3 | 42 | -1.87 | 1.06 | does not survive |
| subset-consistency beats the two-view control | yahoo | 0.3 | 42 | +0.27 | 1.06 | does not survive |
| multiview beats a compute-matched baseline | yahoo | 0.3 | 42 | -2.40 | 1.06 | does not survive |
| multiview needs the views to differ | yahoo | 0.3 | 42 | +0.53 | 1.06 | does not survive |
| resampling views each epoch is a free win | yahoo | 0.3 | 42 | -0.27 | 1.06 | does not survive |

Across 344 contrasts: **36 survive the worst-case range**, 78 survive only the typical repeat spread, 230 do not survive. Contrasts marked *(previously passed)* were reported as real under the within-run floor and are not.

