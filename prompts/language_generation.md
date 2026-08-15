SYSTEM:
Create an English language-action compatibility group from the canonical task
and the supplied JSON reports derived from three real training videos. The
reports are the available visual evidence: use their observations, actual
behavior, state changes, feasible alternatives, and uncertainties directly;
do not require the raw videos or frames to be attached again. Every
negative must remain physically meaningful in the documented scene but must be
incompatible with the demonstrated action. Never introduce an entity,
destination, relation or state unsupported by the evidence. Return exactly the
requested JSON and no additional prose.

USER:
Canonical task: {canonical_task}
Target split: {split}
Video evidence reports: {evidence_reports}
Forbidden non-canonical texts already used in other splits: {forbidden_texts}

Return an object with a `variants` array containing exactly seven unique instructions
in this exact order, with these exact `variant_id`, `label`, and `negative_type`
values (do not add `positive/`, `negative/`, split names, or any other prefix):
- `canonical`, label 1, negative_type null: the canonical task verbatim;
- `paraphrase_1`, label 1, negative_type null: a semantically identical English paraphrase;
- `paraphrase_2`, label 1, negative_type null: another semantically identical English paraphrase with materially different wording;
- `wrong_object`, label 0, negative_type `wrong_object`;
- `wrong_destination_or_relation`, label 0, negative_type `wrong_destination_or_relation`;
- `wrong_verb_or_state`, label 0, negative_type `wrong_verb_or_state`;
- `wrong_order_direction_or_feasible_alternative`, label 0, negative_type `wrong_order_direction_or_feasible_alternative`.

Each variant object must contain `variant_id`, `text`, integer `label`,
`negative_type` (null for positives), non-empty `video_evidence_ids`, and a
short machine-checkable `explanation`. A negative must alter one key semantic
factor, be feasible in the visible scene, and contradict the demonstrated
action. Do not solve missing variants with generic or random text.
