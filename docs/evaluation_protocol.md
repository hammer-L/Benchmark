# Classifier evaluation protocol

Validation traverses the complete `exhaustive_eval/val` loader. Rank-local
records contain instance ID, logit, label, variant, pair ID, episode, task and
negative type; object gather is followed by rank-0 instance-ID deduplication to
remove sampler padding. Every retained pair must contain exactly seven variants.

Paired ranking accuracy is the mean of all `3 × 4 = 12` positive/negative logit
comparisons within a pair (ties count 0.5). Paired margin is the mean of the same
twelve differences. Reports include accuracy, AUROC, average precision, F1,
ECE, four per-negative-type AUROCs and paired metrics at micro, anchor,
episode-macro and task-macro levels.

The validation threshold maximizes F1. Checkpoint ordering is AUROC, then AP,
then lower validation loss. The selected checkpoint stores its threshold. Test
is run once, after selection, with that frozen checkpoint and threshold.

Confidence intervals use 10,000 deterministic seed-42 bootstrap resamples of
episodes (all records in a sampled episode remain clustered). Reports also store
sample counts, quarantine count, threshold source, checkpoint path, metadata
digest and git commit.
