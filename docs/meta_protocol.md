# Metadata protocol 1.0.0

All JSONL objects are UTF-8, one object per line, with sorted keys. IDs use
SHA256 inputs declared by the builder. The stable sample group key is:

```text
pair_id = source_dataset:episode_index:anchor_step
```

`splits.jsonl` is unique on `(source_dataset, episode_index)`. Allocation is
performed independently within `(source_dataset, task_index)` using seed 42,
SHA256-derived randomness and Hamilton largest remainder for train/test/val
ratios 0.6/0.3/0.1. Equal remainders prefer train, then test, then val.

Representative videos are selected only from train. Episodes are sorted by
length, partitioned into three non-empty contiguous bands, and one item per band
is selected by a stable uniform draw. Only `observation.images.image` is used.

Language groups contain variant IDs in the fixed order `canonical`,
`paraphrase_1`, `paraphrase_2`, followed by the four negative type IDs. Text
uniqueness uses NFKC, case-folding, whitespace folding and punctuation removal.
Canonical text may repeat across splits; no other normalized text may do so.

Anchors use half-open ranges and always satisfy
`0 <= anchor_step == action_start < action_end <= episode_length` and
`action_end - action_start == 8`. A task appearing in quarantine is excluded
from every split's anchors.

No metadata value may contain an absolute source path, base64 media, an MP4 or
Parquet payload, or a credential.
