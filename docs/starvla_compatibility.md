# starVLA compatibility

Configure the standard LeRobot loader and add:

```yaml
language_overlay_meta: /path/to/benchmark/meta
language_overlay_split: train
language_overlay_mode: balanced_train
```

Use `balanced_train/train` for optimization and a second loader with
`exhaustive_eval/val` for checkpoint selection. The overlay indexes each anchor
directly in its source `LeRobotSingleDataset`, applies the same transforms and
packing code, then replaces only `lang` and appends classifier/provenance fields.

`balanced_train` has one item per anchor per epoch. Stable label permutations
make an epoch differ by at most one positive/negative and two consecutive epochs
exactly balanced; positive and negative variants rotate through 3 and 4 choices.
`exhaustive_eval` has seven items per anchor in fixed 3-positive/4-negative order.
The reset helper must call `dataset.set_epoch()`.

The baseline freezes the Qwen VLM and action model and trains only
`language_classifier`; VLM unfreezing is a separate ablation. Action shape is
fixed at `[8, 7]`.
