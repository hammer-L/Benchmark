import importlib.util
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock


BUILD_PATH = Path(__file__).resolve().parents[1] / "build.py"
SPEC = importlib.util.spec_from_file_location("libero_benchmark_build", BUILD_PATH)
build = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = build
SPEC.loader.exec_module(build)


class Response:
    headers = {"x-request-id": "request-1"}

    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self.payload = payload
        self.text = text

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def success_response(value):
    return Response(200, {"choices": [{"message": {"content": json.dumps(value)}}]})


def _usable_evidence_report():
    return {
        "observations": [{"observation": "A mug and plate are visible."}],
        "actual_behavior": [{"action": "The robot moves the mug."}],
        "state_changes": [{"change": "The mug ends on the plate."}],
        "feasible_alternatives": [{"task": "Move the mug beside the plate."}],
        "phase_boundaries": {
            "approach_pre_interaction": 0.2,
            "interaction_transport": 0.6,
            "place_or_finalize": 0.9,
        },
        "uncertainties": [],
        "confidence": 0.9,
    }


def _missing_visual_report():
    report = _usable_evidence_report()
    report.update({
        "observations": [{"observation": "No video frames were supplied."}],
        "actual_behavior": [],
        "state_changes": [],
        "feasible_alternatives": [],
        "uncertainties": [{"issue": "The visual demonstration is unavailable."}],
        "confidence": 0.0,
    })
    return report


class SplitAndAnchorTest(unittest.TestCase):
    def test_hamilton_tie_order_and_total(self):
        self.assertEqual(build.hamilton_counts(10), {"train": 6, "test": 3, "val": 1})
        self.assertEqual(build.hamilton_counts(3), {"train": 2, "test": 1, "val": 0})
        for size in range(1, 100):
            self.assertEqual(sum(build.hamilton_counts(size).values()), size)

    def test_split_is_stable_and_disjoint(self):
        episodes = [build.Episode("source", index, 0, "task", 20 + index) for index in range(13)]
        first = build.assign_splits(episodes)
        second = build.assign_splits(list(reversed(episodes)))
        self.assertEqual(first, second)
        keys = [(row["source_dataset"], row["episode_index"]) for row in first]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(build.Counter(row["split"] for row in first), build.Counter(build.hamilton_counts(13)))

    def test_gripper_events_require_stable_hold(self):
        import numpy as np

        actions = np.zeros((20, 7), dtype=np.float32)
        actions[:, 6] = -1
        actions[5:7, 6] = 1  # too short
        actions[10:, 6] = 1
        events = build.gripper_events(actions)
        self.assertEqual([event["step"] for event in events], [10])

    def test_anchor_ranges_and_pair_ids(self):
        import numpy as np

        actions = np.zeros((40, 7), dtype=np.float32)
        actions[:, 0] = 0.1
        actions[:12, 6] = -1
        actions[12:30, 6] = 1
        actions[30:, 6] = -1
        row = {
            "source_dataset": "source", "task_index": 0, "episode_index": 2,
            "split": "train", "episode_length": 40,
        }
        anchors = build.anchors_for_episode(
            row,
            actions,
            {key: value for key, value in zip(build.ANCHOR_TYPES, (0.25, 0.6, 0.85))},
            ["ve_1"],
        )
        self.assertLessEqual(len(anchors), 3)
        for anchor in anchors:
            self.assertEqual(anchor["action_end"] - anchor["action_start"], 8)
            self.assertLessEqual(anchor["action_end"], 40)
            self.assertEqual(anchor["pair_id"], f"source:2:{anchor['anchor_step']}")

    def test_anchor_command_refuses_incomplete_language_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            meta = Path(directory)
            split_row = {
                "source_dataset": "source", "task_index": 0, "episode_index": 2,
                "split": "train", "episode_length": 40,
            }
            build.atomic_write_jsonl(meta / "splits.jsonl", [split_row])
            build.atomic_write_jsonl(meta / "language_bank.jsonl", [])
            build.atomic_write_jsonl(meta / "quarantine.jsonl", [])
            sentinel = [{"sentinel": "keep existing anchors"}]
            build.atomic_write_jsonl(meta / "anchors.jsonl", sentinel)
            with mock.patch.object(build, "META", meta):
                with self.assertRaisesRegex(
                    build.BenchmarkError,
                    r"language stage is incomplete.*1 non-quarantined tasks.*3 missing groups",
                ):
                    build.command_anchors(Namespace(source_root=meta))
            self.assertEqual(build.read_jsonl(meta / "anchors.jsonl"), sentinel)

    def test_missing_language_groups_ignores_quarantined_tasks(self):
        splits = [
            {"source_dataset": "a", "task_index": 0},
            {"source_dataset": "b", "task_index": 1},
        ]
        language = [
            {"source_dataset": "a", "task_index": 0, "split": split}
            for split in build.SPLIT_ORDER
        ]
        self.assertEqual(
            build.missing_language_groups(splits, language, {("b", 1)}), []
        )


class YunwuClientTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cache_patch = mock.patch.object(build, "CACHE", Path(self.temp.name))
        self.cache_patch.start()
        self.client = build.YunwuClient(
            api_key="test-key", base_url="https://example.invalid/v1", model="vision-model", resume=True
        )
        self.messages = [{"role": "user", "content": "test"}]

    def tearDown(self):
        self.cache_patch.stop()
        self.temp.cleanup()

    @mock.patch("httpx.post")
    def test_success_and_resume_cache(self, post):
        post.return_value = success_response({"ok": True})
        first, provenance = self.client.request_json(
            stage="stage", input_sha256="a" * 64, messages=self.messages, messages_digestable={"x": 1}
        )
        second, cached = self.client.request_json(
            stage="stage", input_sha256="a" * 64, messages=self.messages, messages_digestable={"x": 1}
        )
        self.assertEqual(first, second)
        self.assertFalse(provenance["cache_hit"])
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(post.call_count, 1)

    @mock.patch.object(build.time, "sleep", return_value=None)
    @mock.patch("httpx.post")
    def test_429_5xx_and_invalid_json_retry_same_input(self, post, _sleep):
        post.side_effect = [
            Response(429, text="rate limited"),
            Response(503, text="unavailable"),
            Response(200, {"choices": [{"message": {"content": "not-json"}}]}),
            success_response({"ok": True}),
        ]
        value, provenance = self.client.request_json(
            stage="retry", input_sha256="b" * 64, messages=self.messages, messages_digestable={"x": 2}
        )
        self.assertTrue(value["ok"])
        self.assertEqual(provenance["attempts"], 4)
        bodies = [call.kwargs["json"] for call in post.call_args_list]
        self.assertTrue(all(body == bodies[0] for body in bodies))

    @mock.patch.object(build.time, "sleep", return_value=None)
    @mock.patch("httpx.post")
    def test_remote_protocol_error_is_retried(self, post, sleep):
        import httpx

        post.side_effect = [
            httpx.RemoteProtocolError("Server disconnected without sending a response."),
            success_response({"ok": True}),
        ]
        value, provenance = self.client.request_json(
            stage="protocol-retry", input_sha256="c" * 64,
            messages=self.messages, messages_digestable={"x": 3},
        )
        self.assertTrue(value["ok"])
        self.assertEqual(provenance["attempts"], 2)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once()

    @mock.patch.object(build.time, "sleep", return_value=None)
    @mock.patch("httpx.post")
    def test_exhausted_transport_errors_become_benchmark_error(self, post, _sleep):
        import httpx

        post.side_effect = httpx.RemoteProtocolError(
            "Server disconnected without sending a response."
        )
        with self.assertRaisesRegex(
            build.APIError, "transport failure after 6 attempts: RemoteProtocolError"
        ):
            self.client.request_json(
                stage="protocol-failure", input_sha256="d" * 64,
                messages=self.messages, messages_digestable={"x": 4},
            )
        self.assertEqual(post.call_count, 6)

    @mock.patch("httpx.post")
    def test_only_explicit_video_unsupported_triggers_signal(self, post):
        post.return_value = Response(400, text="video_url with video/mp4 is unsupported by this model")
        with self.assertRaises(build.UnsupportedVideoError):
            self.client.request_json(
                stage="video", input_sha256="c" * 64, messages=self.messages, messages_digestable={}
            )

    @mock.patch("httpx.post")
    def test_auth_failure_is_not_video_fallback(self, post):
        post.return_value = Response(401, text="video_url authentication failed")
        with self.assertRaises(build.APIError) as caught:
            self.client.request_json(
                stage="auth", input_sha256="d" * 64, messages=self.messages, messages_digestable={}
            )
        self.assertNotIsInstance(caught.exception, build.UnsupportedVideoError)

    @mock.patch("httpx.post")
    def test_schema_valid_missing_visual_response_triggers_fallback_signal(self, post):
        post.return_value = success_response(_missing_visual_report())
        with self.assertRaises(build.UnsupportedVideoError):
            self.client.request_json(
                stage="video_evidence", input_sha256="e" * 64, messages=self.messages,
                messages_digestable={"input_mode": "video_mp4"},
                validator=build._validate_mp4_evidence_report,
            )
        self.assertEqual(post.call_count, 1)
        self.assertFalse(list(Path(self.temp.name).glob("*.json")))

    def test_usable_evidence_quality_gate(self):
        build._validate_usable_evidence_report(_usable_evidence_report())
        with self.assertRaises(build.APIError):
            build._validate_usable_evidence_report(_missing_visual_report())

    def test_timestamped_frame_fallback_cleans_temp_files(self):
        import cv2
        import numpy as np

        video_path = Path(self.temp.name) / "tiny.avi"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (16, 16))
        self.assertTrue(writer.isOpened())
        for index in range(20):
            writer.write(np.full((16, 16, 3), index, dtype=np.uint8))
        writer.release()
        frame_dir = Path(self.temp.name) / "frames"
        frame_dir.mkdir()
        with mock.patch.object(build.tempfile, "mkdtemp", return_value=str(frame_dir)):
            messages = build.timestamped_frame_messages(
                video_path, "SYSTEM:\nsystem\nUSER:\nuser", {"type": "object"}
            )
        self.assertFalse(frame_dir.exists())
        image_blocks = [item for item in messages[1]["content"] if item["type"] == "image_url"]
        self.assertEqual(len(image_blocks), 16)


class EvidenceRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.meta = self.root / "meta"
        self.meta.mkdir()
        self.meta_patch = mock.patch.object(build, "META", self.meta)
        self.meta_patch.start()

    def tearDown(self):
        self.meta_patch.stop()
        self.temp.cleanup()

    def test_resume_replaces_bad_mp4_evidence_with_timestamped_frames(self):
        split_row = {
            "source_dataset": "source", "task_index": 0, "episode_index": 1,
            "episode_length": 20, "representative_band": "short",
            "source_video_ref": "source/video.mp4", "video_sha256": "f" * 64,
        }
        evidence_id = build.deterministic_id(
            "ve", "source", 1, split_row["video_sha256"], build.PROMPT_VERSION
        )
        bad = {
            "video_evidence_id": evidence_id, "source_dataset": "source", "task_index": 0,
            "episode_index": 1, "episode_length": 20, "length_band": "short",
            "source_video_ref": split_row["source_video_ref"], "video_sha256": split_row["video_sha256"],
            "input_mode": "video_mp4", **_missing_visual_report(),
            "api_provenance": {
                "model": "vision", "prompt_version": build.PROMPT_VERSION,
                "schema_version": build.SCHEMA_VERSION,
            },
        }
        build.atomic_write_jsonl(self.meta / "splits.jsonl", [split_row])
        build.atomic_write_jsonl(self.meta / "video_evidence.jsonl", [bad])
        build.atomic_write_json(self.meta / "benchmark.json", {
            "capability_probe": {"model": "vision", "status": "probed", "input_mode": "video_mp4"},
            "file_sha256": {}, "build_status": "evidence",
        })

        client = mock.Mock()
        client.request_json.return_value = (
            _usable_evidence_report(),
            {
                "model": "vision", "prompt_version": build.PROMPT_VERSION,
                "schema_version": build.SCHEMA_VERSION,
            },
        )
        args = Namespace(
            model="vision", base_url="https://example.invalid/v1", resume=True,
            force_frames=False, source_root=self.root,
        )
        with (
            mock.patch.object(build, "_client", return_value=client),
            mock.patch.object(build, "load_prompt", return_value="SYSTEM:\nsystem\nUSER:\nuser"),
            mock.patch.object(build, "load_schema", return_value={"type": "object"}),
            mock.patch.object(build, "timestamped_frame_messages", return_value=[{"role": "user"}]),
        ):
            build.command_evidence(args)

        call = client.request_json.call_args.kwargs
        self.assertEqual(call["stage"], "video_evidence_frames")
        self.assertEqual(call["messages_digestable"]["input_mode"], "timestamped_frames")
        rows = build.read_jsonl(self.meta / "video_evidence.jsonl")
        self.assertEqual(rows[0]["input_mode"], "timestamped_frames")
        self.assertFalse(build._evidence_quality_errors(rows[0]))


def _evidence_rows():
    return [
        {
            "video_evidence_id": f"ve_{band}", "source_dataset": "source", "task_index": 0,
            "length_band": band, **_usable_evidence_report(),
        }
        for band in ("short", "medium", "long")
    ]


def _valid_group(split):
    variants = []
    for index, variant_id in enumerate(build.VARIANT_IDS):
        text = "canonical task" if index == 0 else f"{split} unique instruction {variant_id}"
        variants.append({
            "variant_id": variant_id, "text": text, "label": int(index < 3),
            "negative_type": None if index < 3 else variant_id,
            "video_evidence_ids": ["ve_short"], "explanation": "supported",
        })
    return {"variants": variants}


class RepairingClient:
    def __init__(self, always_fail=False):
        self.always_fail = always_fail
        self.calls = []

    def request_json(self, **kwargs):
        self.calls.append(kwargs["stage"])
        digest = kwargs["messages_digestable"]
        if kwargs["stage"].startswith("language_generation"):
            split = digest["split"]
            if self.always_fail or (split == "train" and digest["repair_attempt"] == 0):
                return {"variants": []}, {"attempts": 1}
            return _valid_group(split), {"attempts": 1}
        group = digest["group"]
        passed = len(group.get("variants", [])) == 7
        return {
            "pass": passed,
            "variant_verdicts": [{} for _ in range(7)] if passed else [],
            "reason_codes": [] if passed else ["variant_count"],
            "repair_constraints": [] if passed else ["return seven variants"],
        }, {"attempts": 1}


class CrossTaskDuplicateClient:
    def __init__(self):
        self.generation_calls = []

    def request_json(self, **kwargs):
        digest = kwargs["messages_digestable"]
        if kwargs["stage"].startswith("language_generation"):
            task_index = digest["task"][1]
            split = digest["split"]
            repair_attempt = digest["repair_attempt"]
            self.generation_calls.append((task_index, split, repair_attempt))
            group = _valid_group(split)
            group["variants"][0]["text"] = f"canonical task {task_index}"
            if task_index == 1:
                for item in group["variants"]:
                    item["video_evidence_ids"] = ["ve_short_task_1"]
            for item in group["variants"][1:]:
                item["text"] = f"task {task_index} {item['text']} repair {repair_attempt}"
            if split == "train" and repair_attempt == 0:
                group["variants"][3]["text"] = "shared wrong-object instruction"
            return group, {
                "attempts": 1,
                "model": "vision",
                "prompt_version": build.PROMPT_VERSION,
                "schema_version": build.SCHEMA_VERSION,
            }
        group = digest["group"]
        return {
            "pass": True,
            "variant_verdicts": [{} for _ in range(7)],
            "reason_codes": [],
            "repair_constraints": [],
        }, {"attempts": 1}


class LanguageRepairTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.meta = Path(self.temp.name)
        self.meta_patch = mock.patch.object(build, "META", self.meta)
        self.meta_patch.start()
        build.atomic_write_json(self.meta / "benchmark.json", {"file_sha256": {}, "build_status": "evidence"})
        build.atomic_write_jsonl(self.meta / "video_evidence.jsonl", _evidence_rows())
        build.atomic_write_jsonl(
            self.meta / "splits.jsonl",
            [{"source_dataset": "source", "task_index": 0, "canonical_task": "canonical task"}],
        )
        self.args = Namespace(model="vision", base_url="https://example.invalid/v1", resume=True)

    def tearDown(self):
        self.meta_patch.stop()
        self.temp.cleanup()

    def test_audit_failure_is_repaired_then_all_splits_complete(self):
        client = RepairingClient()
        with mock.patch.object(build, "_client", return_value=client):
            build.command_language(self.args)
        rows = build.read_jsonl(self.meta / "language_bank.jsonl")
        self.assertEqual(len(rows), 3)
        self.assertIn("language_generation_r1", client.calls)
        self.assertFalse(build.read_jsonl(self.meta / "quarantine.jsonl"))

    def test_three_failed_repairs_quarantine_entire_task(self):
        client = RepairingClient(always_fail=True)
        with mock.patch.object(build, "_client", return_value=client):
            build.command_language(self.args)
        rows = build.read_jsonl(self.meta / "quarantine.jsonl")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["retry_count"], 3)
        self.assertEqual(build.quarantined_tasks(), {("source", 0)})

    def test_language_prompts_match_validator_and_are_in_cache_digest(self):
        generation = build.load_prompt("language_generation.md")
        audit = build.load_prompt("language_audit.md")
        self.assertIn("these exact `variant_id`", generation)
        self.assertIn("`canonical`, label 1, negative_type null", generation)
        self.assertIn("do not add `positive/`, `negative/`", generation)
        self.assertIn("Local deterministic validation errors: {local_errors}", audit)
        self.assertIn("Cross-split uniqueness is checked deterministically", audit)

        client = RepairingClient()
        recorded = []
        original_request = client.request_json

        def record_request(**kwargs):
            recorded.append(kwargs)
            return original_request(**kwargs)

        client.request_json = record_request
        with mock.patch.object(build, "_client", return_value=client):
            build.command_language(self.args)

        rows = build.read_jsonl(self.meta / "language_bank.jsonl")
        self.assertTrue(rows)
        self.assertTrue(all(
            row["generation_prompt_sha256"] == build.stable_digest(generation)
            and row["audit_prompt_sha256"] == build.stable_digest(audit)
            for row in rows
        ))
        generation_calls = [
            call for call in recorded if call["stage"].startswith("language_generation")
        ]
        audit_calls = [call for call in recorded if call["stage"].startswith("language_audit")]
        self.assertTrue(generation_calls)
        self.assertTrue(audit_calls)
        self.assertTrue(all(
            call["messages_digestable"]["prompt_sha256"] == build.stable_digest(generation)
            for call in generation_calls
        ))
        self.assertTrue(all(
            call["messages_digestable"]["prompt_sha256"] == build.stable_digest(audit)
            for call in audit_calls
        ))
        self.assertIn("Local deterministic validation errors: []", audit_calls[-1]["messages"][1]["content"])

    def test_cross_task_duplicate_is_repaired_before_validation(self):
        evidence = _evidence_rows()
        evidence.extend([
            {
                **row,
                "video_evidence_id": f"{row['video_evidence_id']}_task_1",
                "task_index": 1,
            }
            for row in _evidence_rows()
        ])
        build.atomic_write_jsonl(self.meta / "video_evidence.jsonl", evidence)
        build.atomic_write_jsonl(
            self.meta / "splits.jsonl",
            [
                {"source_dataset": "source", "task_index": task_index, "canonical_task": f"canonical task {task_index}"}
                for task_index in (0, 1)
            ],
        )
        client = CrossTaskDuplicateClient()
        with mock.patch.object(build, "_client", return_value=client):
            build.command_language(self.args)

        self.assertIn((1, "train", 1), client.generation_calls)
        rows = build.read_jsonl(self.meta / "language_bank.jsonl")
        normalized = [
            build.normalize_text(item["text"])
            for row in rows for item in row["variants"][1:]
        ]
        self.assertEqual(len(normalized), len(set(normalized)))

        task_1_train = next(
            row for row in rows if row["task_index"] == 1 and row["split"] == "train"
        )
        next(
            item for item in task_1_train["variants"] if item["variant_id"] == "wrong_object"
        )["text"] = "shared wrong-object instruction"
        build.atomic_write_jsonl(self.meta / "language_bank.jsonl", rows)

        resume_client = CrossTaskDuplicateClient()
        with mock.patch.object(build, "_client", return_value=resume_client):
            build.command_language(self.args)
        self.assertEqual(
            resume_client.generation_calls,
            [(1, "train", 0), (1, "train", 1)],
        )


class ValidationSafetyTest(unittest.TestCase):
    def test_all_json_schemas_parse(self):
        for path in build.SCHEMAS.glob("*.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(value.get("$schema"), "https://json-schema.org/draft/2020-12/schema")

    def test_detects_absolute_paths_media_and_keys(self):
        errors = build._find_forbidden_persisted_values(
            {"a": "/absolute/path", "b": "data:video/mp4;base64,AAAA", "c": "sk-abcdefghijklmnopqrstuv"}
        )
        self.assertEqual(len(errors), 3)

    def test_normalization_collapses_case_punctuation_and_nfkc(self):
        self.assertEqual(build.normalize_text("Ｐｉｃｋ-UP  mug!"), build.normalize_text("pick up mug"))


if __name__ == "__main__":
    unittest.main()
