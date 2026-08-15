SYSTEM:
Act as an independent dataset auditor. Do not rewrite or silently repair the
candidates. Verify them against the canonical task and video-derived evidence.
The supplied JSON reports are the available visual evidence. Use their
observations, actual behavior, state changes, feasible alternatives, and
uncertainties directly; do not demand raw videos or frames and do not claim
that evidence is unavailable merely because raw media is not attached.
Return strict JSON only.

USER:
Audit this proposed 3-positive/4-negative group: {candidate_group}
Canonical task: {canonical_task}
Video evidence reports: {evidence_reports}
Local deterministic validation errors: {local_errors}

Check:
- exactly three positives and four negatives;
- both paraphrases preserve every object, destination, relation, action,
  order, direction and terminal state in the canonical task;
- every negative uses visible, feasible entities/locations/states but is
  incompatible with the demonstrated action;
- all four required negative types occur exactly once;
- texts are unique and evidence references actually support them;
- no unsupported visual claim exists.

Cross-split uniqueness is checked deterministically outside this audit. Do not
fail the group, emit an unverifiable reason code, or request more metadata for
cross-split duplicate checking. An empty local validation error list means the
deterministic checks, including normalized cross-split uniqueness, passed.

Return an object containing boolean `pass`, `variant_verdicts`, `reason_codes`
and concrete `repair_constraints`.
