from __future__ import annotations

import fnmatch
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from av_seld.data.audio_features import extract_features_for_segment, load_audio_cache_segment, wav_duration_seconds
from av_seld.data.augment import FeatureAugmentor
from av_seld.data.labels import (
    fast_max_frame_index,
    load_label_sequence,
    load_sparse_label_cache_raw,
    render_targets,
    render_targets_from_sparse_cache,
    sequence_name_from_label,
    sparse_label_cache_path,
)
from av_seld.data.video_features import detect_visual_cache_root, find_visual_cache_file, load_visual_cache_segment

LOGGER = logging.getLogger("av_seld")


@dataclass
class SequenceRecord:
    sequence: str
    split_dir: str
    label_path: Path
    audio_path: Path
    video_path: Path | None
    visual_cache_path: Path | None
    max_label_frame: int
    duration_sec: float


@dataclass
class ExcludedSequence:
    name: str
    split_dir: str
    reason: str


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def sequence_key(split_dir: str, sequence: str) -> str:
    return f"{split_dir}/{sequence}"


def load_exclusion_list(cfg: dict[str, Any]) -> set[str]:
    path = cfg.get("data", {}).get("exclusion_list")
    if not path:
        return set()
    p = Path(path).expanduser()
    if not p.exists():
        return set()
    return {line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")}


def frame_dir_has_zero_index(frames_root: Path, split_dir: str, sequence: str) -> bool:
    frame_dir = frames_root / split_dir / sequence
    return (frame_dir / f"{sequence}_0000.png").exists()


def scan_sequence_inventory(cfg: dict[str, Any]) -> dict[str, Any]:
    labels_root = Path(cfg["labels_root"]).expanduser()
    audio_root = Path(cfg["audio_root"]).expanduser()
    video_root = Path(cfg["video_root"]).expanduser()
    frames_root = Path(cfg["frames_root"]).expanduser()
    cache_root = detect_visual_cache_root(cfg)
    labels = sorted(labels_root.rglob("*.json"))
    audio = sorted(audio_root.rglob("*.wav"))
    video = sorted(video_root.rglob("*.mp4"))
    missing_video: list[str] = []
    missing_cache: list[str] = []
    missing_frames: list[str] = []
    valid_av: list[str] = []
    for label_path in labels:
        split_dir = label_path.parent.name
        sequence = sequence_name_from_label(label_path)
        key = sequence_key(split_dir, sequence)
        video_path = video_root / split_dir / f"{sequence}.mp4"
        cache_path = find_visual_cache_file(cache_root, split_dir, sequence)
        if not video_path.exists():
            missing_video.append(key)
            continue
        if cache_path is None:
            missing_cache.append(key)
            continue
        if not frame_dir_has_zero_index(frames_root, split_dir, sequence):
            missing_frames.append(key)
        valid_av.append(key)
    excluded = sorted(set(missing_video) | set(missing_cache))
    return {
        "total_audio_sequences": len(audio),
        "total_video_sequences": len(video),
        "total_label_sequences": len(labels),
        "missing_video_sequences": sorted(missing_video),
        "missing_visual_cache_sequences": sorted(missing_cache),
        "missing_frame_dirs_or_0000": sorted(missing_frames),
        "valid_av_sequences": sorted(valid_av),
        "excluded_sequences": excluded,
        "visual_cache_root": str(cache_root) if cache_root else None,
    }


def write_missing_video_exclusion_files(cfg: dict[str, Any], inventory: dict[str, Any] | None = None) -> None:
    inventory = inventory or scan_sequence_inventory(cfg)
    root = Path(cfg["project_root"]).expanduser()
    missing = list(inventory.get("missing_video_sequences", []))
    data_path = root / "data" / "excluded_missing_video_sequences.txt"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    docs_path = root / "docs" / "excluded_missing_video_sequences.md"
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Excluded Missing-Video Sequences",
        "",
        "These sequences have labels and microphone audio but no `video_dev` file and no visual cache. They are excluded from formal AV training, validation, inference, and evaluation when `data.require_video=true`.",
        "",
        f"Count: {len(missing)}",
        "",
    ]
    lines.extend(f"- `{item}`" for item in missing)
    docs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def discover_sequences(
    cfg: dict[str, Any],
    split: str,
    max_sequences: int | None = None,
    return_excluded: bool = False,
) -> list[SequenceRecord] | tuple[list[SequenceRecord], list[ExcludedSequence]]:
    labels_root = Path(cfg["labels_root"]).expanduser()
    audio_root = Path(cfg["audio_root"]).expanduser()
    video_root = Path(cfg["video_root"]).expanduser()
    frames_root = Path(cfg["frames_root"]).expanduser()
    split_cfg = cfg.get("splits", {})
    patterns = split_cfg.get("train_patterns" if split == "train" else "test_patterns", [f"dev-{split}-*"])
    cache_root = detect_visual_cache_root(cfg)
    if cache_root is not None:
        cfg["visual_cache_root"] = str(cache_root)

    data_cfg = cfg.get("data", {})
    require_video = bool(data_cfg.get("require_video", False))
    require_visual_cache = bool(data_cfg.get("require_visual_cache", require_video))
    require_frames = bool(data_cfg.get("require_frames", False))
    exclusions = load_exclusion_list(cfg)
    allow_key = "sequence_allowlist_train" if split == "train" else "sequence_allowlist_test"
    allow = set(data_cfg.get(allow_key, []) or [])

    records: list[SequenceRecord] = []
    excluded: list[ExcludedSequence] = []
    for split_dir in sorted(p.name for p in labels_root.iterdir() if p.is_dir() and _matches_any(p.name, patterns)):
        for label_path in sorted((labels_root / split_dir).glob("*.json")):
            sequence = sequence_name_from_label(label_path)
            if allow and sequence not in allow:
                continue
            key = sequence_key(split_dir, sequence)
            if key in exclusions:
                excluded.append(ExcludedSequence(sequence, split_dir, "listed_in_exclusion_file"))
                continue
            audio_path = audio_root / split_dir / f"{sequence}.wav"
            if not audio_path.exists():
                excluded.append(ExcludedSequence(sequence, split_dir, "missing_audio"))
                continue
            video_path = video_root / split_dir / f"{sequence}.mp4"
            visual_cache = find_visual_cache_file(cache_root, split_dir, sequence)
            if require_video and not video_path.exists():
                excluded.append(ExcludedSequence(sequence, split_dir, "missing_video"))
                continue
            if require_visual_cache and visual_cache is None:
                excluded.append(ExcludedSequence(sequence, split_dir, "missing_visual_cache"))
                continue
            if require_frames and not frame_dir_has_zero_index(frames_root, split_dir, sequence):
                excluded.append(ExcludedSequence(sequence, split_dir, "missing_frames_or_0000"))
                continue
            duration = wav_duration_seconds(audio_path)
            if bool(data_cfg.get("scan_label_max_frame", False)):
                max_frame = fast_max_frame_index(label_path)
            else:
                max_frame = max(0, int(round(duration * int(cfg.get("fps", 10)))) - 1)
            records.append(
                SequenceRecord(
                    sequence=sequence,
                    split_dir=split_dir,
                    label_path=label_path,
                    audio_path=audio_path,
                    video_path=video_path if video_path.exists() else None,
                    visual_cache_path=visual_cache,
                    max_label_frame=max_frame,
                    duration_sec=duration,
                )
            )
            if max_sequences is not None and len(records) >= max_sequences:
                return (records, excluded) if return_excluded else records
    return (records, excluded) if return_excluded else records


class SAISELDSequenceDataset(Dataset):
    """Chunked sequence dataset for SAI-SELD acoustic imaging."""

    def __init__(self, cfg: dict[str, Any], split: str, training: bool = False, max_sequences: int | None = None):
        self.cfg = cfg
        self.split = split
        self.training = training
        discovered = discover_sequences(cfg, split, max_sequences=max_sequences, return_excluded=True)
        self.records, self.excluded = discovered
        data_cfg = cfg.get("data", {})
        self.chunk_frames = int(data_cfg.get("chunk_frames", 96))
        self.map_height = int(data_cfg.get("map_height", cfg.get("model", {}).get("map_height", 45)))
        self.map_width = int(data_cfg.get("map_width", cfg.get("model", {}).get("map_width", 90)))
        self.num_classes = int(cfg.get("num_classes", 13))
        self.max_points = int(data_cfg.get("max_label_points_per_instance", 96))
        self.random_crop = bool(data_cfg.get("train_random_crop", True)) and training
        self.train_samples_per_sequence = max(1, int(data_cfg.get("train_samples_per_sequence", 1)))
        self.event_crop_probability = float(data_cfg.get("train_event_crop_probability", 0.0)) if training else 0.0
        self.eval_full_sequence = bool(data_cfg.get("eval_full_sequence", True))
        self.eval_chunk_stride = max(1, int(data_cfg.get("eval_chunk_stride", self.chunk_frames)))
        self.augmentor = FeatureAugmentor(cfg) if training else None
        if not self.records:
            raise FileNotFoundError(f"No {split} sequences found under {cfg['labels_root']}")
        self.eval_chunks: list[tuple[int, int]] = []
        if not training:
            for record_index, record in enumerate(self.records):
                total = self._total_frames(record)
                if not self.eval_full_sequence or total <= self.chunk_frames:
                    starts = [0]
                else:
                    max_start = total - self.chunk_frames
                    starts = list(range(0, max_start + 1, self.eval_chunk_stride))
                    if starts[-1] != max_start:
                        starts.append(max_start)
                self.eval_chunks.extend((record_index, int(start)) for start in starts)
        self.event_frames_by_record = self._build_event_frame_index() if self.event_crop_probability > 0 else []
        missing_keys = load_exclusion_list(cfg)
        used_keys = {sequence_key(r.split_dir, r.sequence) for r in self.records}
        overlap = sorted(missing_keys & used_keys)
        if bool(data_cfg.get("require_video", False)) and overlap:
            raise AssertionError(f"Missing-video excluded sequences leaked into {split} dataset: {overlap}")

    def __len__(self) -> int:
        if self.training:
            return len(self.records) * self.train_samples_per_sequence
        return len(self.eval_chunks)

    def _total_frames(self, record: SequenceRecord) -> int:
        return max(record.max_label_frame + 1, int(round(record.duration_sec * int(self.cfg.get("fps", 10)))))

    def _build_event_frame_index(self) -> list[dict[int, list[int]]]:
        data_cfg = self.cfg.get("data", {})
        cache_root = data_cfg.get("label_cache_root")
        out: list[dict[int, list[int]]] = []
        for record in self.records:
            by_class: dict[int, list[int]] = {}
            cache_path = (
                sparse_label_cache_path(Path(cache_root).expanduser(), record.split_dir, record.sequence, self.max_points)
                if cache_root
                else None
            )
            if cache_path is not None and cache_path.exists():
                obj = load_sparse_label_cache_raw(str(cache_path))
                frames = obj["frames"].tolist()
                categories = obj["category_ids"].tolist()
                for frame, category in zip(frames, categories):
                    c = int(category)
                    if 0 <= c < self.num_classes:
                        by_class.setdefault(c, []).append(int(frame))
            else:
                label_seq = load_label_sequence(record.label_path, self.max_points)
                for frame, instances in label_seq.instances_by_frame.items():
                    for inst in instances:
                        if 0 <= inst.category_id < self.num_classes:
                            by_class.setdefault(int(inst.category_id), []).append(int(frame))
            out.append({c: sorted(set(frames)) for c, frames in by_class.items()})
        return out

    def _choose_start(self, record: SequenceRecord, record_index: int) -> int:
        total_frames = self._total_frames(record)
        max_start = max(0, total_frames - self.chunk_frames)
        if self.random_crop and max_start > 0:
            by_class = self.event_frames_by_record[record_index] if self.event_frames_by_record else {}
            if by_class and random.random() < self.event_crop_probability:
                category = random.choice(list(by_class))
                event_frame = random.choice(by_class[category])
                event_offset = random.randint(0, self.chunk_frames - 1)
                return min(max(0, event_frame - event_offset), max_start)
            return random.randint(0, max_start)
        return 0

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.training:
            record_index = index % len(self.records)
            start = self._choose_start(self.records[record_index], record_index)
        else:
            record_index, start = self.eval_chunks[index]
        record = self.records[record_index]
        audio = None
        data_cfg = self.cfg.get("data", {})
        use_audio_cache = bool(data_cfg.get("use_audio_cache", self.cfg.get("audio", {}).get("use_cache", False)))
        audio_cache_root = Path(data_cfg.get("audio_cache_root", self.cfg.get("audio_cache_root", ""))).expanduser()
        if use_audio_cache:
            audio = load_audio_cache_segment(audio_cache_root, record.split_dir, record.sequence, start, self.chunk_frames)
        if audio is None:
            audio = extract_features_for_segment(record.audio_path, start, self.chunk_frames, self.cfg)
        visual_pack = load_visual_cache_segment(
            record.visual_cache_path,
            start,
            self.chunk_frames,
            expected_channels=int(self.cfg.get("visual", {}).get("heatmap_channels", 24)),
            visual_cfg=self.cfg.get("visual", {}),
        )
        visual = visual_pack["visual"]
        visual_mask = visual_pack["visual_mask"]
        if self.augmentor is not None:
            audio, visual, visual_mask = self.augmentor(audio, visual, visual_mask)
        visual_pack["visual_token_mask"] = visual_pack["visual_token_mask"] & visual_mask[:, None]
        visual_pack["visual_token_confidence"] = visual_pack["visual_token_confidence"] * visual_pack["visual_token_mask"].float()
        visual_pack["heatmap_embedding"] = visual_pack["heatmap_embedding"] * visual_mask[:, None].to(
            visual_pack["heatmap_embedding"].dtype
        )
        label_cache_root = data_cfg.get("label_cache_root")
        label_cache = (
            sparse_label_cache_path(Path(label_cache_root).expanduser(), record.split_dir, record.sequence, self.max_points)
            if label_cache_root
            else None
        )
        if label_cache is not None and label_cache.exists():
            targets = render_targets_from_sparse_cache(
                label_cache,
                start_frame=start,
                num_frames=self.chunk_frames,
                num_classes=self.num_classes,
                map_height=self.map_height,
                map_width=self.map_width,
                distance_scale_cm=float(self.cfg.get("model", {}).get("distance_scale_cm", 500.0)),
            )
        else:
            label_seq = load_label_sequence(
                record.label_path,
                self.max_points,
                cache_root=Path(label_cache_root).expanduser() if label_cache_root else None,
                split_dir=record.split_dir,
                sequence=record.sequence,
                require_cache=bool(data_cfg.get("require_label_cache", False)),
            )
            targets = render_targets(
                label_seq,
                start_frame=start,
                num_frames=self.chunk_frames,
                num_classes=self.num_classes,
                map_height=self.map_height,
                map_width=self.map_width,
                distance_scale_cm=float(self.cfg.get("model", {}).get("distance_scale_cm", 500.0)),
            )
        return {
            "sequence": record.sequence,
            "split_dir": record.split_dir,
            "start_frame": start,
            "audio_path": str(record.audio_path),
            "label_path": str(record.label_path),
            "audio": audio.float(),
            "visual": visual.float(),
            "visual_mask": visual_mask,
            "visual_tokens": visual_pack["visual_tokens"].float(),
            "visual_token_mask": visual_pack["visual_token_mask"],
            "visual_token_confidence": visual_pack["visual_token_confidence"].float(),
            "heatmap_embedding": visual_pack["heatmap_embedding"].float(),
            "frame_indices": torch.arange(start, start + self.chunk_frames, dtype=torch.long),
            **targets,
        }
