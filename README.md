# LIBERO Language Compatibility Benchmark

This directory is a reproducible metadata overlay for four local LIBERO LeRobot
datasets. It never copies or edits source MP4/Parquet assets. Persisted source
references are relative to the runtime `--source-root`; API payload media exists
only in memory, and frame fallback files are always removed from a system temp
directory.

The frozen protocol is **3 positive + 4 negative** language variants per
`(source_dataset, task_index, split)`, evaluated at 8-step action anchors.

## Build

Local-only stages do not need credentials:

```bash
python build.py scan --source-root /runtime/libero/root
python build.py split --source-root /runtime/libero/root
python build.py anchors --source-root /runtime/libero/root
python build.py validate --source-root /runtime/libero/root
```

The complete build uses an explicit vision-capable model:

```bash
export YUNWU_API_KEY=...
python build.py all \
  --source-root /runtime/libero/root \
  --model <vision-capable-model> \
  --base-url https://yunwu.ai/v1 \
  --resume
```

Available subcommands are `scan`, `split`, `evidence`, `language`, `anchors`,
`validate`, and `all`. `evidence`, `language`, and `all` reject an omitted model.
`--resume` reuses only structured cached responses whose key includes stage,
model, prompt/schema versions, generation parameters, visual input SHA256, and
input JSON digest. MP4 and timestamped-frame requests use separate cache stages.
If a provider accepts an MP4 request but returns a schema-valid report indicating
that no visual media was available, the builder treats that as unsupported media
and automatically retries with sixteen timestamped JPEG frames. Pass
`--force-frames` to `evidence` or `all` to skip the MP4 attempt entirely.

## Outputs

- `meta/benchmark.json`: frozen versions, settings, capability probe and file digests.
- `meta/splits.jsonl`: one deterministic split row per source episode; selected
  train representatives carry short/medium/long band and relative video ref.
- `meta/video_evidence.jsonl`: blind visual reports and request provenance.
- `meta/language_bank.jsonl`: audited split-local seven-variant groups.
- `meta/anchors.jsonl`: valid half-open `[action_start, action_end)` ranges.
- `meta/quarantine.jsonl`: structured failures; a quarantined task is omitted
  from anchors across all splits.

Never commit a Yunwu key. If a key was exposed, rotate/revoke it at the provider;
cleaning this working tree does not rewrite repository history.

See [metadata protocol](docs/meta_protocol.md), [evaluation protocol](docs/evaluation_protocol.md),
and [starVLA integration](docs/starvla_compatibility.md).

完整中文操作步骤见 [使用说明](docs/使用说明.md)。
完整的设计、构建算法、评估协议与局限性分析见 [技术报告](docs/技术报告.md)。
