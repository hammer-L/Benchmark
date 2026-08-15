#!/usr/bin/env python3
"""Build the LIBERO language/action compatibility benchmark overlay.

The builder never copies source media or parquet files.  Persisted source
references are POSIX relative paths rooted at ``--source-root``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import re
import shutil
import string
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence


PROTOCOL_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0.0"
PROMPT_VERSION = "1.0.0"
SEED = 42
ACTION_HORIZON = 8
SPLIT_RATIOS = {"train": 0.6, "test": 0.3, "val": 0.1}
SPLIT_ORDER = ("train", "test", "val")
SOURCE_DATASETS = (
    "libero_object_no_noops_1.0.0_lerobot",
    "libero_goal_no_noops_1.0.0_lerobot",
    "libero_spatial_no_noops_1.0.0_lerobot",
    "libero_10_no_noops_1.0.0_lerobot",
)
CAMERA_KEY = "observation.images.image"
NEGATIVE_TYPES = (
    "wrong_object",
    "wrong_destination_or_relation",
    "wrong_verb_or_state",
    "wrong_order_direction_or_feasible_alternative",
)
VARIANT_IDS = (
    "canonical",
    "paraphrase_1",
    "paraphrase_2",
    *NEGATIVE_TYPES,
)
ANCHOR_TYPES = (
    "approach_pre_interaction",
    "interaction_transport",
    "place_or_finalize",
)
BASE_URL = "https://yunwu.ai/v1"
FRAME_COUNT = 16
MAX_SEMANTIC_REPAIRS = 3
VISUAL_UNAVAILABLE_MARKERS = (
    "no video frames",
    "no video or visual",
    "no visual content",
    "no visual demonstration",
    "no visual evidence",
    "no visual media",
    "no accessible visual",
    "no image or video",
    "video frames were not supplied",
    "video frames were not provided",
    "visual demonstration is unavailable",
    "visual demonstration was unavailable",
)

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
CACHE = ROOT / ".cache" / "yunwu"
PROMPTS = ROOT / "prompts"
SCHEMAS = ROOT / "schemas"


class BenchmarkError(RuntimeError):
    pass


class APIError(BenchmarkError):
    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class UnsupportedVideoError(APIError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_digest(*parts: Any) -> str:
    payload = "\x1f".join(canonical_json(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_seed(*parts: Any) -> int:
    return int(stable_digest(SEED, *parts)[:16], 16)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise BenchmarkError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
    tmp.replace(path)


def relative_ref(source_dataset: str, subpath: str) -> str:
    ref = PurePosixPath(source_dataset) / PurePosixPath(subpath)
    if ref.is_absolute() or ".." in ref.parts:
        raise BenchmarkError(f"unsafe source reference: {ref}")
    return ref.as_posix()


def resolve_ref(source_root: Path, ref: str) -> Path:
    pure = PurePosixPath(ref)
    if pure.is_absolute() or ".." in pure.parts:
        raise BenchmarkError(f"unsafe persisted source reference: {ref!r}")
    root = source_root.resolve()
    resolved = (root / Path(*pure.parts)).resolve()
    if root != resolved and root not in resolved.parents:
        raise BenchmarkError(f"source reference escapes --source-root: {ref!r}")
    return resolved


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = "".join(" " if ch in string.punctuation or unicodedata.category(ch).startswith("P") else ch for ch in value)
    return " ".join(value.split())


def deterministic_id(prefix: str, *parts: Any, length: int = 20) -> str:
    return f"{prefix}_{stable_digest(*parts)[:length]}"


def source_paths(source_root: Path, source_dataset: str) -> tuple[Path, Path, Path]:
    dataset = source_root / source_dataset
    return dataset, dataset / "meta" / "tasks.jsonl", dataset / "meta" / "episodes.jsonl"


@dataclass(frozen=True)
class Episode:
    source_dataset: str
    episode_index: int
    task_index: int
    canonical_task: str
    episode_length: int


def scan_sources(source_root: Path) -> list[Episode]:
    episodes: list[Episode] = []
    for source_dataset in SOURCE_DATASETS:
        dataset, task_path, episode_path = source_paths(source_root, source_dataset)
        info_path = dataset / "meta" / "info.json"
        for required in (task_path, episode_path, info_path):
            if not required.is_file():
                raise BenchmarkError(f"missing required source metadata: {required}")
        tasks = read_jsonl(task_path)
        task_by_text = {row["task"]: int(row["task_index"]) for row in tasks}
        if len(tasks) != 10 or len(task_by_text) != 10:
            raise BenchmarkError(f"{source_dataset}: expected 10 unique tasks, found {len(task_by_text)}")
        seen_episodes: set[int] = set()
        for row in read_jsonl(episode_path):
            task_texts = row.get("tasks", [])
            if len(task_texts) != 1:
                raise BenchmarkError(
                    f"{source_dataset} episode {row.get('episode_index')}: expected exactly one task"
                )
            canonical_task = task_texts[0]
            if canonical_task not in task_by_text:
                raise BenchmarkError(f"{source_dataset}: unknown task text {canonical_task!r}")
            episode_index = int(row["episode_index"])
            if episode_index in seen_episodes:
                raise BenchmarkError(f"{source_dataset}: duplicate episode {episode_index}")
            seen_episodes.add(episode_index)
            episodes.append(
                Episode(
                    source_dataset=source_dataset,
                    episode_index=episode_index,
                    task_index=task_by_text[canonical_task],
                    canonical_task=canonical_task,
                    episode_length=int(row["length"]),
                )
            )
        info = read_json(info_path)
        if len(seen_episodes) != int(info["total_episodes"]):
            raise BenchmarkError(f"{source_dataset}: episode count disagrees with info.json")
    task_keys = {(episode.source_dataset, episode.task_index) for episode in episodes}
    if len(task_keys) != 40:
        raise BenchmarkError(f"expected 40 source tasks, found {len(task_keys)}")
    return episodes


def hamilton_counts(size: int) -> dict[str, int]:
    exact = {split: size * ratio for split, ratio in SPLIT_RATIOS.items()}
    result = {split: math.floor(value) for split, value in exact.items()}
    remaining = size - sum(result.values())
    priority = {split: index for index, split in enumerate(SPLIT_ORDER)}
    ranked = sorted(SPLIT_ORDER, key=lambda split: (-(exact[split] - result[split]), priority[split]))
    for split in ranked[:remaining]:
        result[split] += 1
    return result


def assign_splits(episodes: Sequence[Episode]) -> list[dict[str, Any]]:
    strata: dict[tuple[str, int], list[Episode]] = defaultdict(list)
    for episode in episodes:
        strata[(episode.source_dataset, episode.task_index)].append(episode)
    rows: list[dict[str, Any]] = []
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda episode: episode.episode_index)
        rng = random.Random(stable_seed("split", *key))
        rng.shuffle(group)
        counts = hamilton_counts(len(group))
        offset = 0
        for split in SPLIT_ORDER:
            for episode in group[offset : offset + counts[split]]:
                rows.append(
                    {
                        "source_dataset": episode.source_dataset,
                        "episode_index": episode.episode_index,
                        "task_index": episode.task_index,
                        "canonical_task": episode.canonical_task,
                        "episode_length": episode.episode_length,
                        "split": split,
                        "split_seed_sha256": stable_digest(SEED, "split", *key),
                        "representative_band": None,
                        "source_video_ref": None,
                        "video_sha256": None,
                    }
                )
            offset += counts[split]
    return sorted(rows, key=lambda row: (row["source_dataset"], row["episode_index"]))


def _nonempty_length_bands(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if len(rows) < 3:
        raise BenchmarkError("each task needs at least three train episodes for representative videos")
    ordered = sorted(rows, key=lambda row: (row["episode_length"], row["episode_index"]))
    quotient, remainder = divmod(len(ordered), 3)
    sizes = [quotient + (1 if index < remainder else 0) for index in range(3)]
    bands, offset = [], 0
    for size in sizes:
        bands.append(ordered[offset : offset + size])
        offset += size
    return bands


def add_representative_videos(rows: list[dict[str, Any]], source_root: Path) -> None:
    train_by_task: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            train_by_task[(row["source_dataset"], row["task_index"])].append(row)
    for key, train_rows in sorted(train_by_task.items()):
        for band_name, band in zip(("short", "medium", "long"), _nonempty_length_bands(train_rows)):
            selected = random.Random(stable_seed("representative", *key, band_name)).choice(band)
            info = read_json(source_root / selected["source_dataset"] / "meta" / "info.json")
            video_subpath = info["video_path"].format(
                episode_chunk=selected["episode_index"] // int(info["chunks_size"]),
                video_key=CAMERA_KEY,
                episode_index=selected["episode_index"],
            )
            ref = relative_ref(selected["source_dataset"], video_subpath)
            video_path = resolve_ref(source_root, ref)
            if not video_path.is_file():
                raise BenchmarkError(f"missing representative video: {ref}")
            selected["representative_band"] = band_name
            selected["source_video_ref"] = ref
            selected["video_sha256"] = sha256_file(video_path)


def benchmark_manifest(*, source_summary: dict[str, Any], model: str | None = None, base_url: str = BASE_URL) -> dict[str, Any]:
    existing = read_json(META / "benchmark.json") if (META / "benchmark.json").exists() else {}
    capability = existing.get(
        "capability_probe", {"model": model, "status": "not_probed", "input_mode": None}
    )
    if not capability:
        capability = {"model": model, "status": "not_probed", "input_mode": None}
    if model and capability.get("model") != model:
        capability = {"model": model, "status": "not_probed", "input_mode": None}
    return {
        "protocol_version": PROTOCOL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "seed": SEED,
        "source_datasets": list(SOURCE_DATASETS),
        "source_summary": source_summary,
        "split_ratios": SPLIT_RATIOS,
        "split_allocation": "hamilton_largest_remainder",
        "split_tie_order": list(SPLIT_ORDER),
        "action_horizon": ACTION_HORIZON,
        "api_base_url": base_url.rstrip("/"),
        "model": model,
        "generation": {"temperature": 0, "response_format": "json_object"},
        "frame_fallback_count": FRAME_COUNT,
        "capability_probe": capability,
        "build_status": existing.get("build_status", "scanned"),
        "file_sha256": existing.get("file_sha256", {}),
    }


def source_summary(episodes: Sequence[Episode]) -> dict[str, Any]:
    per_source = Counter(episode.source_dataset for episode in episodes)
    return {
        "episode_count": len(episodes),
        "task_count": len({(episode.source_dataset, episode.task_index) for episode in episodes}),
        "episodes_per_source": dict(sorted(per_source.items())),
    }


def update_manifest(*, status: str | None = None, model: str | None = None, base_url: str | None = None) -> None:
    manifest_path = META / "benchmark.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
    else:
        manifest = benchmark_manifest(source_summary={})
    if status:
        manifest["build_status"] = status
    if model:
        manifest["model"] = model
    if base_url:
        manifest["api_base_url"] = base_url.rstrip("/")
    digests = {}
    for name in ("splits.jsonl", "video_evidence.jsonl", "language_bank.jsonl", "anchors.jsonl", "quarantine.jsonl"):
        path = META / name
        if path.exists():
            digests[name] = sha256_file(path)
    manifest["file_sha256"] = digests
    atomic_write_json(manifest_path, manifest)


def command_scan(args: argparse.Namespace) -> None:
    episodes = scan_sources(args.source_root)
    manifest = benchmark_manifest(
        source_summary=source_summary(episodes), model=getattr(args, "model", None), base_url=args.base_url
    )
    manifest["build_status"] = "scanned"
    atomic_write_json(META / "benchmark.json", manifest)
    print(canonical_json(manifest["source_summary"]))


def command_split(args: argparse.Namespace) -> None:
    episodes = scan_sources(args.source_root)
    rows = assign_splits(episodes)
    add_representative_videos(rows, args.source_root)
    atomic_write_jsonl(META / "splits.jsonl", rows)
    update_manifest(status="split", model=getattr(args, "model", None), base_url=args.base_url)
    print(f"wrote {len(rows)} episode assignments and 120 representative video references")


def load_prompt(name: str) -> str:
    path = PROMPTS / name
    if not path.is_file():
        raise BenchmarkError(f"missing prompt: {path}")
    return path.read_text(encoding="utf-8")


def load_schema(name: str) -> dict[str, Any]:
    return read_json(SCHEMAS / name)


def extract_json_payload(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        raise APIError(f"model returned invalid JSON: {exc}", retryable=True) from exc
    if not isinstance(value, dict):
        raise APIError("model response must be a JSON object", retryable=True)
    return value


def _unsupported_video_response(status: int, message: str) -> bool:
    if status not in (400, 404, 415, 422):
        return False
    lowered = message.casefold()
    media_marker = any(marker in lowered for marker in ("video_url", "video/mp4", "video input", "mp4"))
    unsupported_marker = any(
        marker in lowered for marker in ("not support", "unsupported", "invalid content type", "unknown content", "only image")
    )
    return media_marker and unsupported_marker


class YunwuClient:
    def __init__(self, *, api_key: str, base_url: str, model: str, resume: bool):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.resume = resume
        self.max_attempts = 6

    def _cache_path(self, stage: str, input_sha256: str, messages_digestable: Any) -> Path:
        key = stable_digest(
            stage,
            self.model,
            PROMPT_VERSION,
            SCHEMA_VERSION,
            {"temperature": 0, "response_format": "json_object"},
            input_sha256,
            messages_digestable,
        )
        return CACHE / f"{stage}-{key}.json"

    def request_json(
        self,
        *,
        stage: str,
        input_sha256: str,
        messages: list[dict[str, Any]],
        messages_digestable: Any,
        validator: Any | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cache_path = self._cache_path(stage, input_sha256, messages_digestable)
        if self.resume and cache_path.exists():
            cached = read_json(cache_path)
            try:
                if validator is not None:
                    validator(cached["response"])
                return cached["response"], cached["provenance"] | {"cache_hit": True}
            except APIError:
                cache_path.unlink(missing_ok=True)
        try:
            import httpx
        except ImportError as exc:
            raise BenchmarkError("httpx is required for Yunwu API commands") from exc
        request_body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = httpx.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=request_body,
                    timeout=180.0,
                )
                if _unsupported_video_response(response.status_code, response.text):
                    raise UnsupportedVideoError(response.text[:1000], status=response.status_code)
                if response.status_code in (401, 403):
                    raise APIError("Yunwu authentication failed; rotate/check YUNWU_API_KEY", status=response.status_code)
                if response.status_code == 429 or response.status_code >= 500:
                    raise APIError(response.text[:1000], status=response.status_code, retryable=True)
                if response.status_code >= 400:
                    raise APIError(response.text[:1000], status=response.status_code)
                envelope = response.json()
                content = envelope["choices"][0]["message"]["content"]
                parsed = extract_json_payload(content)
                if validator is not None:
                    validator(parsed)
                provenance = {
                    "provider": "yunwu_openai_compatible",
                    "base_url": self.base_url,
                    "model": self.model,
                    "temperature": 0,
                    "prompt_version": PROMPT_VERSION,
                    "schema_version": SCHEMA_VERSION,
                    "request_id": response.headers.get("x-request-id"),
                    "attempts": attempt,
                    "cache_key": cache_path.stem,
                    "cache_hit": False,
                }
                atomic_write_json(cache_path, {"response": parsed, "provenance": provenance})
                return parsed, provenance
            except UnsupportedVideoError:
                raise
            except APIError as exc:
                last_error = exc
                if not exc.retryable or attempt == self.max_attempts:
                    raise
            # ``RemoteProtocolError`` (for example, an upstream closing the
            # connection before response headers arrive) is a TransportError,
            # but it is neither a TimeoutException nor a NetworkError.  Catch
            # the common transport base class so every transient HTTP transport
            # failure follows the same bounded retry policy.
            except httpx.TransportError as exc:
                last_error = exc
                if attempt == self.max_attempts:
                    raise APIError(
                        f"Yunwu transport failure after {attempt} attempts: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
            except (KeyError, IndexError, json.JSONDecodeError, APIError) as exc:
                last_error = exc
                if isinstance(exc, APIError) and not exc.retryable:
                    raise
                if attempt == self.max_attempts:
                    raise APIError(f"invalid API response after {attempt} attempts: {exc}") from exc
            delay = min(30.0, 0.75 * (2 ** (attempt - 1)))
            delay += random.Random(stable_seed("retry", cache_path.name, attempt)).uniform(0, delay * 0.25)
            time.sleep(delay)
        raise APIError(f"API request failed: {last_error}")


def video_messages(video_path: Path, prompt: str, schema: dict[str, Any]) -> list[dict[str, Any]]:
    encoded = base64.b64encode(video_path.read_bytes()).decode("ascii")
    return [
        {"role": "system", "content": prompt.split("USER:", 1)[0].replace("SYSTEM:", "").strip()},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt.split("USER:", 1)[1].strip() + "\nJSON schema:\n" + canonical_json(schema)},
                {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}},
            ],
        },
    ]


def _uniform_frame_indices(frame_total: int) -> list[int]:
    if frame_total < 1:
        raise BenchmarkError("video has no decodable frames")
    return [round(index * (frame_total - 1) / (FRAME_COUNT - 1)) for index in range(FRAME_COUNT)]


def _decode_uniform_frames_pyav(video_path: Path) -> list[tuple[float, Any]]:
    try:
        import av
    except ImportError as exc:
        raise BenchmarkError("PyAV is not installed") from exc

    def frame_count() -> int:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            if int(stream.frames or 0) > 0:
                return int(stream.frames)
            return sum(1 for _ in container.decode(stream))

    total = frame_count()
    indices = _uniform_frame_indices(total)
    ordinals_by_index: dict[int, list[int]] = defaultdict(list)
    for ordinal, frame_index in enumerate(indices):
        ordinals_by_index[frame_index].append(ordinal)
    selected: list[tuple[float, Any] | None] = [None] * FRAME_COUNT
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 1.0
        for frame_index, frame in enumerate(container.decode(stream)):
            for ordinal in ordinals_by_index.get(frame_index, []):
                timestamp = float(frame.time) if frame.time is not None else frame_index / fps
                selected[ordinal] = (timestamp, frame.to_ndarray(format="bgr24"))
            if frame_index >= indices[-1]:
                break
    if any(item is None for item in selected):
        raise BenchmarkError(f"PyAV decoded fewer than {total} advertised frames from {video_path.name}")
    return [item for item in selected if item is not None]


def _decode_uniform_frames_opencv(video_path: Path) -> list[tuple[float, Any]]:
    try:
        import cv2
    except ImportError as exc:
        raise BenchmarkError("opencv-python is not installed") from exc
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise BenchmarkError(f"OpenCV could not open {video_path.name}")
        frame_total = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 1.0
        result = []
        for frame_index in _uniform_frame_indices(frame_total):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise BenchmarkError(f"OpenCV failed reading frame {frame_index} from {video_path.name}")
            result.append((frame_index / fps, frame))
        return result
    finally:
        capture.release()


def _decode_uniform_frames(video_path: Path) -> list[tuple[float, Any]]:
    errors = []
    for decoder in (_decode_uniform_frames_pyav, _decode_uniform_frames_opencv):
        try:
            return decoder(video_path)
        except Exception as exc:
            errors.append(f"{decoder.__name__}: {exc}")
    raise BenchmarkError(f"could not decode {video_path.name}; " + "; ".join(errors))


def timestamped_frame_messages(video_path: Path, prompt: str, schema: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        import cv2
    except ImportError as exc:
        raise BenchmarkError("opencv-python is required to encode timestamped JPEG frames") from exc
    temp_dir = Path(tempfile.mkdtemp(prefix="libero-benchmark-frames-"))
    try:
        frames = _decode_uniform_frames(video_path)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": prompt.split("USER:", 1)[1].strip() + "\nJSON schema:\n" + canonical_json(schema)}
        ]
        for ordinal, (timestamp, frame) in enumerate(frames):
            frame_path = temp_dir / f"frame-{ordinal:02d}.jpg"
            if not cv2.imwrite(str(frame_path), frame):
                raise BenchmarkError(f"failed writing temporary frame {ordinal}")
            content.append({"type": "text", "text": f"Frame {ordinal + 1}/{FRAME_COUNT}, t={timestamp:.3f}s"})
            encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
        return [
            {"role": "system", "content": prompt.split("USER:", 1)[0].replace("SYSTEM:", "").strip()},
            {"role": "user", "content": content},
        ]
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _validate_evidence_report(report: dict[str, Any]) -> None:
    required = (
        "observations", "actual_behavior", "state_changes", "feasible_alternatives",
        "phase_boundaries", "uncertainties", "confidence",
    )
    missing = [key for key in required if key not in report]
    if missing:
        raise APIError(f"video evidence missing fields: {missing}", retryable=True)
    for key in ("observations", "actual_behavior", "state_changes", "feasible_alternatives", "uncertainties"):
        if not isinstance(report[key], list):
            raise APIError(f"video evidence field {key} must be an array", retryable=True)
    confidence = report["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise APIError("video evidence confidence must be a number in [0,1]", retryable=True)
    boundaries = report["phase_boundaries"]
    if not isinstance(boundaries, dict):
        raise APIError("phase_boundaries must be an object", retryable=True)
    for key in ANCHOR_TYPES:
        if key not in boundaries:
            raise APIError(f"phase_boundaries missing {key}", retryable=True)
        value = boundaries[key]
        if isinstance(value, dict):
            value = value.get("boundary", value.get("end", value.get("start")))
        if not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
            raise APIError(f"phase boundary {key} must be in [0,1]", retryable=True)


def _evidence_quality_errors(report: dict[str, Any]) -> list[str]:
    """Return semantic failures that make a structurally valid report unusable."""
    errors = []
    for key in ("observations", "actual_behavior", "state_changes"):
        value = report.get(key)
        if not isinstance(value, list) or not value:
            errors.append(f"empty_{key}")
    confidence = report.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or confidence <= 0:
        errors.append("nonpositive_confidence")
    serialized = canonical_json(report).casefold()
    if any(marker in serialized for marker in VISUAL_UNAVAILABLE_MARKERS):
        errors.append("visual_input_unavailable")
    return sorted(set(errors))


def _validate_usable_evidence_report(report: dict[str, Any]) -> None:
    _validate_evidence_report(report)
    errors = _evidence_quality_errors(report)
    if errors:
        raise APIError(f"unusable visual evidence: {','.join(errors)}")


def _validate_mp4_evidence_report(report: dict[str, Any]) -> None:
    _validate_evidence_report(report)
    errors = _evidence_quality_errors(report)
    if errors:
        raise UnsupportedVideoError(
            "model returned a schema-valid response without consuming the MP4: " + ",".join(errors)
        )


def _client(args: argparse.Namespace) -> YunwuClient:
    api_key = os.environ.get("YUNWU_API_KEY")
    if not api_key:
        raise BenchmarkError("YUNWU_API_KEY is required for this command")
    return YunwuClient(api_key=api_key, base_url=args.base_url, model=args.model, resume=args.resume)


def command_evidence(args: argparse.Namespace) -> None:
    if not (META / "splits.jsonl").exists():
        command_split(args)
    selected = [row for row in read_jsonl(META / "splits.jsonl") if row.get("representative_band")]
    existing = {row["video_evidence_id"]: row for row in read_jsonl(META / "video_evidence.jsonl")}
    client = _client(args)
    prompt = load_prompt("video_analysis.md")
    schema = load_schema("video_evidence_report.schema.json")
    manifest = read_json(META / "benchmark.json")
    probe = manifest.get("capability_probe", {})
    force_frames = getattr(args, "force_frames", False)
    input_mode = "timestamped_frames" if force_frames else (
        probe.get("input_mode") if probe.get("model") == args.model else None
    )
    matching_existing = [
        report for report in existing.values()
        if report.get("api_provenance", {}).get("model") == args.model
    ]
    if input_mode != "timestamped_frames" and any(
        _evidence_quality_errors(report) for report in matching_existing
    ):
        # A provider may accept video_url and return HTTP 200 while silently
        # dropping the media. Recover from that false capability probe without
        # paying for another known-bad MP4 request.
        input_mode = "timestamped_frames"
        print("detected unusable cached MP4 evidence; switching to timestamped frames")
    for selected_index, row in enumerate(selected, 1):
        evidence_id = deterministic_id(
            "ve", row["source_dataset"], row["episode_index"], row["video_sha256"], PROMPT_VERSION
        )
        if args.resume and evidence_id in existing:
            existing_report = existing[evidence_id]
            provenance = existing_report.get("api_provenance", {})
            if (
                provenance.get("model") == args.model
                and provenance.get("prompt_version") == PROMPT_VERSION
                and provenance.get("schema_version") == SCHEMA_VERSION
                and not _evidence_quality_errors(existing_report)
                and (not force_frames or existing_report.get("input_mode") == "timestamped_frames")
            ):
                continue
        video_path = resolve_ref(args.source_root, row["source_video_ref"])
        digestable_base = {
            "prompt_sha256": stable_digest(prompt),
            "schema_sha256": stable_digest(schema),
            "source": {key: row[key] for key in ("source_dataset", "episode_index", "task_index", "video_sha256")},
        }
        requested_mode = input_mode or "video_mp4"
        if requested_mode == "timestamped_frames":
            messages = timestamped_frame_messages(video_path, prompt, schema)
            stage = "video_evidence_frames"
            validator = _validate_usable_evidence_report
        else:
            messages = video_messages(video_path, prompt, schema)
            stage = "video_evidence"
            validator = _validate_mp4_evidence_report
        try:
            report, provenance = client.request_json(
                stage=stage, input_sha256=row["video_sha256"], messages=messages,
                messages_digestable={**digestable_base, "input_mode": requested_mode}, validator=validator
            )
            input_mode = requested_mode
        except UnsupportedVideoError:
            input_mode = "timestamped_frames"
            messages = timestamped_frame_messages(video_path, prompt, schema)
            report, provenance = client.request_json(
                stage="video_evidence_frames", input_sha256=row["video_sha256"], messages=messages,
                messages_digestable={**digestable_base, "input_mode": input_mode},
                validator=_validate_usable_evidence_report
            )
        _validate_usable_evidence_report(report)
        existing[evidence_id] = {
            "video_evidence_id": evidence_id,
            "source_dataset": row["source_dataset"],
            "task_index": row["task_index"],
            "episode_index": row["episode_index"],
            "episode_length": row["episode_length"],
            "length_band": row["representative_band"],
            "source_video_ref": row["source_video_ref"],
            "video_sha256": row["video_sha256"],
            "input_mode": input_mode,
            **report,
            "api_provenance": provenance,
        }
        atomic_write_jsonl(META / "video_evidence.jsonl", sorted(existing.values(), key=lambda item: item["video_evidence_id"]))
        manifest = read_json(META / "benchmark.json")
        manifest["capability_probe"] = {"model": args.model, "status": "probed", "input_mode": input_mode}
        atomic_write_json(META / "benchmark.json", manifest)
        if selected_index == 1 or selected_index % 10 == 0 or selected_index == len(selected):
            print(f"video evidence progress: {selected_index}/{len(selected)} mode={input_mode}")
    update_manifest(status="evidence", model=args.model, base_url=args.base_url)
    print(f"video evidence complete: {len(existing)}/{len(selected)}")


def text_messages(prompt_text: str) -> list[dict[str, Any]]:
    if "USER:" not in prompt_text:
        raise BenchmarkError("prompt must contain USER: separator")
    system, user = prompt_text.split("USER:", 1)
    return [
        {"role": "system", "content": system.replace("SYSTEM:", "").strip()},
        {"role": "user", "content": user.strip()},
    ]


def _validate_language_group(
    group: dict[str, Any], evidence_ids: set[str], canonical_task: str | None = None
) -> list[str]:
    errors: list[str] = []
    variants = group.get("variants")
    if not isinstance(variants, list) or len(variants) != 7:
        return ["variant_count"]
    ids = [item.get("variant_id") for item in variants]
    if ids != list(VARIANT_IDS):
        errors.append("variant_order_or_ids")
    labels = [item.get("label") for item in variants]
    if labels != [1, 1, 1, 0, 0, 0, 0]:
        errors.append("label_pattern")
    negatives = [item.get("negative_type") for item in variants[3:]]
    if negatives != list(NEGATIVE_TYPES):
        errors.append("negative_types")
    if any(item.get("negative_type") is not None for item in variants[:3]):
        errors.append("positive_negative_type")
    if canonical_task is not None and variants[0].get("text") != canonical_task:
        errors.append("canonical_not_verbatim")
    texts = [item.get("text") for item in variants]
    if not all(isinstance(text, str) and text.strip() for text in texts):
        errors.append("empty_text")
    elif len({normalize_text(text) for text in texts}) != 7:
        errors.append("duplicate_text")
    for item in variants:
        refs = item.get("video_evidence_ids")
        if not isinstance(refs, list) or not refs or not set(refs).issubset(evidence_ids):
            errors.append(f"invalid_evidence:{item.get('variant_id')}")
        if not isinstance(item.get("explanation"), str) or not item["explanation"].strip():
            errors.append(f"missing_explanation:{item.get('variant_id')}")
    return errors


def _audit_passes(audit: dict[str, Any]) -> bool:
    return audit.get("pass") is True and isinstance(audit.get("variant_verdicts"), list)


def _upsert_quarantine(row: dict[str, Any]) -> None:
    rows = read_jsonl(META / "quarantine.jsonl")
    key = (row["source_dataset"], row["task_index"], row.get("split"), row["failed_stage"])
    retained = [
        item for item in rows
        if (item["source_dataset"], item["task_index"], item.get("split"), item["failed_stage"]) != key
    ]
    retained.append(row)
    atomic_write_jsonl(META / "quarantine.jsonl", sorted(retained, key=lambda item: canonical_json(item)))


def _remove_quarantine(source_dataset: str, task_index: int, split: str) -> None:
    rows = read_jsonl(META / "quarantine.jsonl")
    retained = [
        item for item in rows
        if not (
            item["source_dataset"] == source_dataset
            and int(item["task_index"]) == task_index
            and item.get("split") == split
            and item.get("failed_stage") == "language_audit"
        )
    ]
    if len(retained) != len(rows):
        atomic_write_jsonl(META / "quarantine.jsonl", retained)


def command_language(args: argparse.Namespace) -> None:
    evidence = read_jsonl(META / "video_evidence.jsonl")
    if not evidence:
        raise BenchmarkError("video_evidence.jsonl is empty; run evidence first")
    unusable = [
        (report.get("video_evidence_id", "<unknown>"), _evidence_quality_errors(report))
        for report in evidence if _evidence_quality_errors(report)
    ]
    if unusable:
        example_id, example_errors = unusable[0]
        raise BenchmarkError(
            f"refusing language generation: {len(unusable)} unusable video evidence reports; "
            f"example {example_id} ({','.join(example_errors)}). Rerun evidence with --force-frames --resume"
        )
    by_task: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for report in evidence:
        by_task[(report["source_dataset"], int(report["task_index"]))].append(report)
    split_rows = read_jsonl(META / "splits.jsonl")
    canonical_by_task = {
        (row["source_dataset"], int(row["task_index"])): row["canonical_task"] for row in split_rows
    }
    existing_rows = read_jsonl(META / "language_bank.jsonl")
    existing = {(row["source_dataset"], int(row["task_index"]), row["split"]): row for row in existing_rows}
    client = _client(args)
    generation_template = load_prompt("language_generation.md")
    audit_template = load_prompt("language_audit.md")
    generation_prompt_sha256 = stable_digest(generation_template)
    audit_prompt_sha256 = stable_digest(audit_template)
    generated_noncanonical: list[str] = []
    for task_key in sorted(by_task):
        reports = sorted(by_task[task_key], key=lambda row: row["length_band"])
        if len(reports) != 3:
            raise BenchmarkError(f"{task_key}: expected exactly 3 evidence reports, found {len(reports)}")
        canonical_task = canonical_by_task[task_key]
        evidence_sha256 = stable_digest(reports)
        for split in SPLIT_ORDER:
            key = (*task_key, split)
            if args.resume and key in existing:
                existing_row = existing[key]
                provenance = existing_row.get("generation_provenance", {})
                used_normalized = {normalize_text(text) for text in generated_noncanonical}
                existing_duplicates = [
                    item.get("text", "") for item in existing_row.get("variants", [])[1:]
                    if normalize_text(item.get("text", "")) in used_normalized
                ]
                if (
                    provenance.get("model") == args.model
                    and provenance.get("prompt_version") == PROMPT_VERSION
                    and provenance.get("schema_version") == SCHEMA_VERSION
                    and existing_row.get("evidence_sha256") == evidence_sha256
                    and existing_row.get("generation_prompt_sha256") == generation_prompt_sha256
                    and existing_row.get("audit_prompt_sha256") == audit_prompt_sha256
                    and not existing_duplicates
                ):
                    _remove_quarantine(task_key[0], task_key[1], split)
                    generated_noncanonical.extend(item["text"] for item in existing_row["variants"][1:])
                    continue
                del existing[key]
                atomic_write_jsonl(
                    META / "language_bank.jsonl",
                    sorted(existing.values(), key=lambda item: (
                        item["source_dataset"], item["task_index"], SPLIT_ORDER.index(item["split"])
                    )),
                )
            repair_constraints: dict[str, Any] | None = None
            final_group = None
            final_generation_provenance = None
            final_audit = None
            final_audit_provenance = None
            for repair_attempt in range(MAX_SEMANTIC_REPAIRS + 1):
                prompt = generation_template.format(
                    canonical_task=canonical_task,
                    split=split,
                    evidence_reports=canonical_json(reports),
                    forbidden_texts=canonical_json(generated_noncanonical),
                )
                if repair_constraints is not None:
                    prompt += "\n\nPrevious independent audit reason codes and mandatory repair constraints:\n" + canonical_json(repair_constraints)
                digestable = {
                    "task": task_key,
                    "split": split,
                    "evidence_sha256": stable_digest(reports),
                    "forbidden_sha256": stable_digest(generated_noncanonical),
                    "prompt_sha256": generation_prompt_sha256,
                    "repair_attempt": repair_attempt,
                    "repair_constraints": repair_constraints,
                }
                group, generation_provenance = client.request_json(
                    stage=f"language_generation_r{repair_attempt}",
                    input_sha256=stable_digest(task_key, split, reports),
                    messages=text_messages(prompt),
                    messages_digestable=digestable,
                )
                local_errors = _validate_language_group(
                    group, {report["video_evidence_id"] for report in reports}, canonical_task
                )
                cross_duplicates = [
                    item["text"] for item in group.get("variants", [])[1:]
                    if normalize_text(item.get("text", "")) in {normalize_text(text) for text in generated_noncanonical}
                ]
                if cross_duplicates:
                    local_errors.append("cross_split_duplicate")
                audit_prompt = audit_template.format(
                    candidate_group=canonical_json(group),
                    canonical_task=canonical_task,
                    evidence_reports=canonical_json(reports),
                    local_errors=canonical_json(sorted(set(local_errors))),
                )
                audit, audit_provenance = client.request_json(
                    stage=f"language_audit_r{repair_attempt}",
                    input_sha256=stable_digest(task_key, split, group, reports),
                    messages=text_messages(audit_prompt),
                    messages_digestable={
                        "group": group,
                        "local_errors": local_errors,
                        "prompt_sha256": audit_prompt_sha256,
                    },
                )
                if not local_errors and _audit_passes(audit):
                    final_group = group
                    final_generation_provenance = generation_provenance
                    final_audit = audit
                    final_audit_provenance = audit_provenance
                    break
                repair_constraints = {
                    "local_reason_codes": sorted(set(local_errors)),
                    "audit_reason_codes": audit.get("reason_codes", []),
                    "repair_constraints": audit.get("repair_constraints", []),
                }
            if final_group is None:
                _upsert_quarantine(
                    {
                        "source_dataset": task_key[0],
                        "task_index": task_key[1],
                        "split": split,
                        "failed_stage": "language_audit",
                        "retry_count": MAX_SEMANTIC_REPAIRS,
                        "error": repair_constraints,
                        "video_evidence_ids": [report["video_evidence_id"] for report in reports],
                    }
                )
                print(f"quarantined {task_key} after split={split}", file=sys.stderr)
                break
            row = {
                "language_group_id": deterministic_id("lg", *task_key, split, PROMPT_VERSION),
                "source_dataset": task_key[0],
                "task_index": task_key[1],
                "split": split,
                "canonical_task": canonical_task,
                "evidence_sha256": evidence_sha256,
                "generation_prompt_sha256": generation_prompt_sha256,
                "audit_prompt_sha256": audit_prompt_sha256,
                "variants": final_group["variants"],
                "generation_provenance": final_generation_provenance,
                "audit": final_audit,
                "audit_provenance": final_audit_provenance,
            }
            existing[key] = row
            _remove_quarantine(task_key[0], task_key[1], split)
            generated_noncanonical.extend(item["text"] for item in row["variants"][1:])
            atomic_write_jsonl(
                META / "language_bank.jsonl",
                sorted(existing.values(), key=lambda item: (item["source_dataset"], item["task_index"], SPLIT_ORDER.index(item["split"]))),
            )
    update_manifest(status="language", model=args.model, base_url=args.base_url)
    print(f"language groups complete: {len(existing)}")


def load_actions(source_root: Path, split_row: dict[str, Any]):
    try:
        import numpy as np
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise BenchmarkError("numpy and pyarrow are required for anchor extraction") from exc
    info = read_json(source_root / split_row["source_dataset"] / "meta" / "info.json")
    subpath = info["data_path"].format(
        episode_chunk=split_row["episode_index"] // int(info["chunks_size"]),
        episode_index=split_row["episode_index"],
    )
    ref = relative_ref(split_row["source_dataset"], subpath)
    table = pq.read_table(resolve_ref(source_root, ref), columns=["action"])
    column = table.column("action").combine_chunks()
    values = column.to_pylist()
    actions = np.asarray(values, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] < 7:
        raise BenchmarkError(f"{ref}: expected action shape [T,>=7], got {actions.shape}")
    if actions.shape[0] != split_row["episode_length"]:
        raise BenchmarkError(f"{ref}: action length disagrees with episodes.jsonl")
    return actions[:, :7], ref


def gripper_events(actions: Any, stable_steps: int = 4) -> list[dict[str, Any]]:
    import numpy as np
    gripper = np.asarray(actions[:, 6], dtype=np.float32)
    if len(gripper) < stable_steps + 1 or float(gripper.max() - gripper.min()) < 1e-6:
        return []
    threshold = float((gripper.max() + gripper.min()) / 2.0)
    states = gripper > threshold
    events = []
    for index in range(1, len(states) - stable_steps + 1):
        if states[index] == states[index - 1]:
            continue
        if bool(np.all(states[index : index + stable_steps] == states[index])):
            events.append(
                {
                    "step": index,
                    "from": int(states[index - 1]),
                    "to": int(states[index]),
                    "stable_steps": stable_steps,
                }
            )
    # Collapse noisy events closer than the required stability window.
    retained = []
    for event in events:
        if not retained or event["step"] - retained[-1]["step"] >= stable_steps:
            retained.append(event)
    return retained


def phase_boundary_value(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value) if 0 <= float(value) <= 1 else None
    if isinstance(value, dict):
        for key in ("boundary", "end", "start", "midpoint"):
            if key in value:
                result = phase_boundary_value(value[key])
                if result is not None:
                    return result
    return None


def task_phase_boundaries(evidence_rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    import numpy as np
    result = {}
    for anchor_type, fallback in zip(ANCHOR_TYPES, (0.25, 0.60, 0.85)):
        values = [phase_boundary_value(row.get("phase_boundaries", {}).get(anchor_type)) for row in evidence_rows]
        values = [value for value in values if value is not None]
        result[anchor_type] = float(np.median(values)) if values else fallback
    return result


def choose_anchor(actions: Any, target: int, events: list[dict[str, Any]]) -> tuple[int | None, dict[str, Any]]:
    import numpy as np
    length = len(actions)
    legal_max = length - ACTION_HORIZON
    if legal_max < 0:
        return None, {"fallback": True, "reason": "episode_shorter_than_horizon"}
    candidates = range(max(0, target - 16), min(legal_max, target + 16) + 1)
    magnitudes = np.linalg.norm(actions[:, :6], axis=1)
    event_steps = {event["step"] for event in events}
    scored = []
    for start in candidates:
        end = start + ACTION_HORIZON
        contains_event = any(start <= step < end for step in event_steps)
        motion = float(magnitudes[start:end].sum())
        scored.append(((int(contains_event), motion, -abs(start - target), -start), start, contains_event, motion))
    if not scored:
        return None, {"fallback": True, "reason": "no_legal_candidate"}
    _, selected, contains_event, motion = max(scored)
    return selected, {"contains_gripper_event": contains_event, "motion_magnitude": motion}


def anchors_for_episode(
    row: dict[str, Any], actions: Any, phase_boundaries: dict[str, float], evidence_ids: list[str]
) -> list[dict[str, Any]]:
    events = gripper_events(actions)
    length = len(actions)
    phase_targets = {key: round(value * max(length - 1, 0)) for key, value in phase_boundaries.items()}
    targets: dict[str, tuple[int, str]] = {}
    if events:
        first = events[0]["step"]
        last = events[-1]["step"]
        targets["approach_pre_interaction"] = (max(0, first - ACTION_HORIZON + 1), "gripper+video")
        if len(events) >= 2:
            targets["interaction_transport"] = ((first + last) // 2, "gripper+video")
            targets["place_or_finalize"] = (last, "gripper+video")
        else:
            targets["interaction_transport"] = (phase_targets["interaction_transport"], "video")
            targets["place_or_finalize"] = (phase_targets["place_or_finalize"], "video")
    else:
        for anchor_type in ANCHOR_TYPES:
            targets[anchor_type] = (phase_targets[anchor_type], "video_or_fraction_fallback")
    candidates = []
    for priority, anchor_type in enumerate(ANCHOR_TYPES):
        target, method = targets[anchor_type]
        selected, selection = choose_anchor(actions, target, events)
        if selected is None:
            continue
        candidates.append(
            {
                "source_dataset": row["source_dataset"],
                "task_index": row["task_index"],
                "episode_index": row["episode_index"],
                "split": row["split"],
                "anchor_type": anchor_type,
                "anchor_step": selected,
                "action_start": selected,
                "action_end": selected + ACTION_HORIZON,
                "episode_length": length,
                "pair_id": f"{row['source_dataset']}:{row['episode_index']}:{selected}",
                "selection_method": method,
                "target_step": target,
                "event_info": {"gripper_events": events, **selection},
                "fallback": method == "video_or_fraction_fallback" and not evidence_ids,
                "video_evidence_ids": evidence_ids,
                "_priority": priority,
            }
        )
    # Multiple semantic targets may resolve to the same legal chunk.
    deduplicated = {}
    for candidate in candidates:
        step = candidate["anchor_step"]
        previous = deduplicated.get(step)
        rank = (
            candidate["selection_method"] == "gripper+video",
            candidate["event_info"]["contains_gripper_event"],
            -candidate["_priority"],
        )
        if previous is None:
            deduplicated[step] = candidate
        else:
            previous_rank = (
                previous["selection_method"] == "gripper+video",
                previous["event_info"]["contains_gripper_event"],
                -previous["_priority"],
            )
            if rank > previous_rank:
                deduplicated[step] = candidate
    result = sorted(deduplicated.values(), key=lambda item: item["_priority"])
    for item in result:
        item.pop("_priority", None)
    return result[:3]


def quarantined_tasks() -> set[tuple[str, int]]:
    return {(row["source_dataset"], int(row["task_index"])) for row in read_jsonl(META / "quarantine.jsonl")}


def missing_language_groups(
    split_rows: Sequence[dict[str, Any]],
    language_rows: Sequence[dict[str, Any]],
    excluded: set[tuple[str, int]],
) -> list[tuple[str, int, str]]:
    """Return required language groups absent for non-quarantined tasks."""
    task_keys = sorted({
        (row["source_dataset"], int(row["task_index"])) for row in split_rows
    })
    existing = {
        (row["source_dataset"], int(row["task_index"]), row["split"])
        for row in language_rows
    }
    return [
        (*task_key, split)
        for task_key in task_keys if task_key not in excluded
        for split in SPLIT_ORDER if (*task_key, split) not in existing
    ]


def command_anchors(args: argparse.Namespace) -> None:
    split_rows = read_jsonl(META / "splits.jsonl")
    if not split_rows:
        command_split(args)
        split_rows = read_jsonl(META / "splits.jsonl")
    excluded = quarantined_tasks()
    missing_groups = missing_language_groups(
        split_rows, read_jsonl(META / "language_bank.jsonl"), excluded
    )
    if missing_groups:
        incomplete_tasks = {(source, task_index) for source, task_index, _ in missing_groups}
        example = missing_groups[0]
        raise BenchmarkError(
            "refusing anchors: language stage is incomplete for "
            f"{len(incomplete_tasks)} non-quarantined tasks "
            f"({len(missing_groups)} missing groups); example {example}. "
            "Run the language command with --resume before anchors"
        )
    evidence_by_task: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for evidence in read_jsonl(META / "video_evidence.jsonl"):
        evidence_by_task[(evidence["source_dataset"], int(evidence["task_index"]))].append(evidence)
    result = []
    for row in split_rows:
        task_key = (row["source_dataset"], int(row["task_index"]))
        if task_key in excluded:
            continue
        actions, _ = load_actions(args.source_root, row)
        reports = evidence_by_task.get(task_key, [])
        boundaries = task_phase_boundaries(reports)
        evidence_ids = [report["video_evidence_id"] for report in reports]
        result.extend(anchors_for_episode(row, actions, boundaries, evidence_ids))
    atomic_write_jsonl(
        META / "anchors.jsonl",
        sorted(result, key=lambda item: (item["source_dataset"], item["episode_index"], item["anchor_step"])),
    )
    update_manifest(status="anchors")
    print(f"wrote {len(result)} anchors; excluded {len(excluded)} quarantined tasks")


def _ensure_no_forbidden_assets() -> list[str]:
    errors = []
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.casefold() in (".mp4", ".parquet"):
            errors.append(f"forbidden benchmark asset: {path.relative_to(ROOT)}")
    return errors


def _find_forbidden_persisted_values(value: Any, location: str = "$") -> list[str]:
    errors = []
    if isinstance(value, dict):
        for key, child in value.items():
            errors.extend(_find_forbidden_persisted_values(child, f"{location}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_find_forbidden_persisted_values(child, f"{location}[{index}]"))
    elif isinstance(value, str):
        if value.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", value):
            errors.append(f"absolute path at {location}")
        if "base64," in value or value.startswith("data:video") or value.startswith("data:image"):
            errors.append(f"embedded media at {location}")
        if re.search(r"\bsk-[A-Za-z0-9_-]{16,}\b", value):
            errors.append(f"credential-like value at {location}")
    return errors


def validate_meta(*, require_complete: bool = False, source_root: Path | None = None) -> list[str]:
    errors = _ensure_no_forbidden_assets()
    manifest_path = META / "benchmark.json"
    if not manifest_path.exists():
        return errors + ["missing benchmark.json"]
    files = {
        "benchmark": [read_json(manifest_path)],
        "splits": read_jsonl(META / "splits.jsonl"),
        "evidence": read_jsonl(META / "video_evidence.jsonl"),
        "language": read_jsonl(META / "language_bank.jsonl"),
        "anchors": read_jsonl(META / "anchors.jsonl"),
        "quarantine": read_jsonl(META / "quarantine.jsonl"),
    }
    for name, rows in files.items():
        errors.extend(f"{name}: {error}" for error in _find_forbidden_persisted_values(rows))
    splits = files["splits"]
    keys = [(row.get("source_dataset"), row.get("episode_index")) for row in splits]
    if len(keys) != len(set(keys)):
        errors.append("splits: duplicate (source_dataset, episode_index)")
    task_splits: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in splits:
        task_splits[(row["source_dataset"], int(row["task_index"]))][row["split"]].append(row)
        if row.get("representative_band") and row["split"] != "train":
            errors.append("splits: representative video outside train")
        if row.get("representative_band"):
            ref, digest = row.get("source_video_ref"), row.get("video_sha256")
            if not isinstance(ref, str) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                errors.append(f"splits: invalid representative source ref/hash for {row['source_dataset']}:{row['episode_index']}")
            elif source_root is not None:
                try:
                    video_path = resolve_ref(source_root, ref)
                    if not video_path.is_file() or sha256_file(video_path) != digest:
                        errors.append(f"splits: representative SHA256 mismatch for {ref}")
                except BenchmarkError as exc:
                    errors.append(f"splits: {exc}")
    for task_key, per_split in task_splits.items():
        total = sum(len(rows) for rows in per_split.values())
        expected = hamilton_counts(total)
        actual = {split: len(per_split.get(split, [])) for split in SPLIT_ORDER}
        if actual != expected:
            errors.append(f"splits: {task_key} allocation {actual}, expected {expected}")
        bands = Counter(row["representative_band"] for row in per_split["train"] if row.get("representative_band"))
        if bands != Counter({"short": 1, "medium": 1, "long": 1}):
            errors.append(f"splits: {task_key} representative bands invalid: {dict(bands)}")
    evidence_ids = {row.get("video_evidence_id") for row in files["evidence"]}
    if None in evidence_ids:
        errors.append("evidence: missing video_evidence_id")
    representative_keys = {
        (row["source_dataset"], row["episode_index"], row["video_sha256"])
        for row in splits if row.get("representative_band")
    }
    for row in files["evidence"]:
        if (row["source_dataset"], row["episode_index"], row["video_sha256"]) not in representative_keys:
            errors.append(f"evidence: source/hash is not a selected train representative: {row.get('video_evidence_id')}")
    language_keys = set()
    normalized_noncanonical: set[str] = set()
    for row in files["language"]:
        key = (row["source_dataset"], int(row["task_index"]), row["split"])
        if key in language_keys:
            errors.append(f"language: duplicate group {key}")
        language_keys.add(key)
        group_errors = _validate_language_group(row, evidence_ids)
        errors.extend(f"language {key}: {error}" for error in group_errors)
        variants = row.get("variants", [])
        if variants and variants[0].get("text") != row.get("canonical_task"):
            errors.append(f"language {key}: canonical is not verbatim")
        for item in variants[1:]:
            normalized = normalize_text(item.get("text", ""))
            if normalized in normalized_noncanonical:
                errors.append(f"language: cross-split duplicate {normalized!r}")
            normalized_noncanonical.add(normalized)
    anchor_ids = set()
    split_lookup = {(row["source_dataset"], row["episode_index"]): row for row in splits}
    excluded = quarantined_tasks()
    for row in files["anchors"]:
        identity = (row["source_dataset"], row["episode_index"], row["anchor_step"])
        if identity in anchor_ids:
            errors.append(f"anchors: duplicate {identity}")
        anchor_ids.add(identity)
        if row["pair_id"] != f"{row['source_dataset']}:{row['episode_index']}:{row['anchor_step']}":
            errors.append(f"anchors: invalid pair_id {identity}")
        if not (0 <= row["anchor_step"] and row["action_start"] == row["anchor_step"] and row["action_end"] - row["action_start"] == ACTION_HORIZON and row["action_end"] <= row["episode_length"]):
            errors.append(f"anchors: illegal action range {identity}")
        split_row = split_lookup.get((row["source_dataset"], row["episode_index"]))
        if split_row is None or split_row["split"] != row["split"] or split_row["task_index"] != row["task_index"]:
            errors.append(f"anchors: source IDs disagree with splits for {identity}")
        if (row["source_dataset"], int(row["task_index"])) in excluded:
            errors.append(f"anchors: quarantined task was not excluded for {identity}")
    if require_complete:
        missing_groups = missing_language_groups(splits, files["language"], excluded)
        for task_key in sorted({(source, task_index) for source, task_index, _ in missing_groups}):
            errors.append(f"language: incomplete non-quarantined task {task_key}")
    return errors


def command_validate(args: argparse.Namespace) -> None:
    errors = validate_meta(require_complete=args.require_complete, source_root=args.source_root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise BenchmarkError(f"validation failed with {len(errors)} error(s)")
    update_manifest(status="validated" if args.require_complete else "local_validated")
    print("validation passed")


def command_all(args: argparse.Namespace) -> None:
    command_scan(args)
    command_split(args)
    command_evidence(args)
    command_language(args)
    command_anchors(args)
    args.require_complete = True
    command_validate(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, handler in (
        ("scan", command_scan),
        ("split", command_split),
        ("evidence", command_evidence),
        ("language", command_language),
        ("anchors", command_anchors),
        ("validate", command_validate),
        ("all", command_all),
    ):
        child = subparsers.add_parser(command)
        child.add_argument("--source-root", type=Path, required=True)
        child.add_argument("--base-url", default=BASE_URL)
        child.add_argument("--resume", action="store_true")
        if command in ("evidence", "language", "all"):
            child.add_argument("--model", required=True, help="Explicit vision-capable Yunwu model name")
        else:
            child.add_argument("--model", default=None)
        if command in ("evidence", "all"):
            child.add_argument(
                "--force-frames", action="store_true",
                help="send sixteen timestamped JPEG frames instead of an MP4 video_url",
            )
        if command == "validate":
            child.add_argument("--require-complete", action="store_true")
        child.set_defaults(func=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.source_root = args.source_root.resolve()
    META.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        args.func(args)
    except BenchmarkError as exc:
        print(f"benchmark build failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
