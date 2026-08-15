# Implementation and recovery plan

1. `scan` verifies four sources, forty task strata, one task per episode, and
   source metadata counts without writing a source root.
2. `split` performs stable SHA256-seeded Hamilton allocation and chooses three
   train-only main-camera representatives per task.
3. `evidence` submits blind visual evidence. It probes MP4 first and switches a
   model to sixteen timestamped frames after either an explicit unsupported-media
   response or a schema-valid response indicating that the visual input was not
   consumed. Authentication, network and service errors never trigger fallback.
4. `language` independently generates and audits every split. An initial result
   plus three targeted repairs are allowed; persistent failure quarantines the task.
5. `anchors` combines action/gripper events with task-level visual phases and
   writes only legal eight-step chunks.
6. `validate` checks protocol invariants, references, hashes, ranges, uniqueness,
   forbidden assets, embedded media, absolute paths and credential-like strings.

Every successful API response is committed atomically to `.cache/yunwu/` and
the corresponding JSONL is rewritten atomically. Re-run the failed command with
`--resume`; deleting cache is not required. Cache files contain no request media.
