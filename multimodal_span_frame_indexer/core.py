"""Core multimodal timeline synchronization, spatial IoU matching, and drift detection."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set


class ArtifactModality(str, Enum):
    AUDIO = "audio"
    VIDEO_FRAME = "video_frame"
    OCR_BOX = "ocr_box"
    LLM_SPAN = "llm_span"
    TOOL_SPAN = "tool_span"


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned 2D bounding box with Intersection-over-Union calculation."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width < 0 or self.height < 0:
            raise ValueError("BoundingBox width and height must be non-negative")

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: "BoundingBox") -> float:
        """Computes Intersection-over-Union in [0.0, 1.0]."""
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.width, other.x + other.width)
        y2 = min(self.y + self.height, other.y + other.height)
        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        inter = inter_w * inter_h
        if inter == 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0


@dataclass(frozen=True)
class MultimodalArtifact:
    """Single timestamped multimodal artifact or span."""

    artifact_id: str
    modality: ArtifactModality
    start_ms: float
    end_ms: float
    payload: Dict[str, Any] = field(default_factory=dict)
    bbox: Optional[BoundingBox] = None
    parent_span_id: Optional[str] = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.artifact_id.strip():
            raise ValueError("artifact_id must be non-empty")
        if self.end_ms < self.start_ms:
            raise ValueError(f"Artifact {self.artifact_id} end_ms ({self.end_ms}) < start_ms ({self.start_ms})")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be within [0.0, 1.0]")

    def overlaps(self, start_ms: float, end_ms: float) -> bool:
        return self.start_ms <= end_ms and self.end_ms >= start_ms


@dataclass(frozen=True)
class TimelineSlice:
    """Fixed-width synchronized view of all active artifacts in [start_ms, end_ms]."""

    start_ms: float
    end_ms: float
    artifacts: List[MultimodalArtifact]
    active_modalities: List[str]
    ocr_text_summary: str


@dataclass(frozen=True)
class SyncDriftIssue:
    """Detected clock or parent-window misalignment between artifact and parent span."""

    artifact_id: str
    parent_span_id: str
    drift_ms: float
    issue_type: str


class MultimodalTimelineIndex:
    """Synchronizes multimodal artifacts onto a queryable timeline and spatial index."""

    def __init__(self, drift_tolerance_ms: float = 50.0) -> None:
        if drift_tolerance_ms < 0:
            raise ValueError("drift_tolerance_ms must be non-negative")
        self.drift_tolerance_ms = drift_tolerance_ms
        self._artifacts: Dict[str, MultimodalArtifact] = {}

    def add_artifact(self, artifact: MultimodalArtifact) -> None:
        """Inserts or updates an artifact in the timeline index."""
        self._artifacts[artifact.artifact_id] = artifact

    def add_many(self, artifacts: Iterable[MultimodalArtifact]) -> None:
        for art in artifacts:
            self.add_artifact(art)

    def all_artifacts(self) -> List[MultimodalArtifact]:
        return sorted(self._artifacts.values(), key=lambda a: (a.start_ms, a.end_ms, a.artifact_id))

    def query_range(
        self,
        start_ms: float,
        end_ms: float,
        modalities: Optional[Sequence[ArtifactModality]] = None,
    ) -> List[MultimodalArtifact]:
        """Returns sorted artifacts overlapping [start_ms, end_ms]."""
        if end_ms < start_ms:
            raise ValueError("end_ms must be >= start_ms")
        allowed: Optional[Set[ArtifactModality]] = set(modalities) if modalities else None
        hits = [
            a
            for a in self.all_artifacts()
            if a.overlaps(start_ms, end_ms) and (allowed is None or a.modality in allowed)
        ]
        return hits

    def query_at(
        self,
        timestamp_ms: float,
        modalities: Optional[Sequence[ArtifactModality]] = None,
    ) -> List[MultimodalArtifact]:
        """Returns artifacts active at an exact timestamp."""
        return self.query_range(timestamp_ms, timestamp_ms, modalities=modalities)

    def query_spatial(
        self,
        timestamp_ms: float,
        region: BoundingBox,
        min_iou: float = 0.1,
    ) -> List[MultimodalArtifact]:
        """Returns active artifacts at timestamp_ms whose bbox meets min_iou with region."""
        if not (0.0 <= min_iou <= 1.0):
            raise ValueError("min_iou must be in [0.0, 1.0]")
        hits: List[MultimodalArtifact] = []
        for art in self.query_at(timestamp_ms):
            if art.bbox is not None and art.bbox.iou(region) >= min_iou:
                hits.append(art)
        return hits

    def detect_sync_drift(self) -> List[SyncDriftIssue]:
        """Finds artifacts referencing missing parent spans or exceeding drift tolerance."""
        issues: List[SyncDriftIssue] = []
        for art in self.all_artifacts():
            if not art.parent_span_id:
                continue
            parent = self._artifacts.get(art.parent_span_id)
            if parent is None:
                issues.append(
                    SyncDriftIssue(
                        artifact_id=art.artifact_id,
                        parent_span_id=art.parent_span_id,
                        drift_ms=0.0,
                        issue_type="missing_parent_span",
                    )
                )
                continue
            early_drift = max(0.0, parent.start_ms - art.start_ms)
            late_drift = max(0.0, art.end_ms - parent.end_ms)
            max_drift = max(early_drift, late_drift)
            if max_drift > self.drift_tolerance_ms:
                issues.append(
                    SyncDriftIssue(
                        artifact_id=art.artifact_id,
                        parent_span_id=art.parent_span_id,
                        drift_ms=round(max_drift, 2),
                        issue_type="clock_window_drift",
                    )
                )
        return issues

    def align_to_spans(self) -> Dict[str, List[MultimodalArtifact]]:
        """Groups non-span artifacts under each overlapping or explicitly linked span."""
        spans = [
            a
            for a in self.all_artifacts()
            if a.modality in (ArtifactModality.LLM_SPAN, ArtifactModality.TOOL_SPAN)
        ]
        grouped: Dict[str, List[MultimodalArtifact]] = {s.artifact_id: [] for s in spans}
        for art in self.all_artifacts():
            if art.modality in (ArtifactModality.LLM_SPAN, ArtifactModality.TOOL_SPAN):
                continue
            if art.parent_span_id and art.parent_span_id in grouped:
                grouped[art.parent_span_id].append(art)
                continue
            for sp in spans:
                if art.overlaps(sp.start_ms - self.drift_tolerance_ms, sp.end_ms + self.drift_tolerance_ms):
                    grouped[sp.artifact_id].append(art)
        return grouped

    def build_buckets(self, bucket_ms: float = 250.0) -> List[TimelineSlice]:
        """Partitions the trace timeline into uniform bucket_ms debug slices."""
        if bucket_ms <= 0:
            raise ValueError("bucket_ms must be positive")
        items = self.all_artifacts()
        if not items:
            return []
        min_t = min(a.start_ms for a in items)
        max_t = max(a.end_ms for a in items)
        slices: List[TimelineSlice] = []
        cur = min_t
        while cur < max_t or (cur == min_t and max_t == min_t):
            end = cur + bucket_ms
            hits = [
                a
                for a in items
                if (a.start_ms < end and a.end_ms > cur)
                or (a.start_ms == a.end_ms and cur <= a.start_ms <= end)
            ]
            if hits:
                modalities = sorted({a.modality.value for a in hits})
                ocr_texts = [
                    str(a.payload.get("text", "")).strip()
                    for a in hits
                    if a.modality == ArtifactModality.OCR_BOX and a.payload.get("text")
                ]
                slices.append(
                    TimelineSlice(
                        start_ms=round(cur, 2),
                        end_ms=round(end, 2),
                        artifacts=hits,
                        active_modalities=modalities,
                        ocr_text_summary=" | ".join(ocr_texts),
                    )
                )
            cur = end
        return slices

    def export_timeline_json(self, bucket_ms: float = 250.0) -> Dict[str, Any]:
        """Exports aligned spans, buckets, and sync drift diagnostics as JSON."""
        buckets = self.build_buckets(bucket_ms=bucket_ms)
        drifts = self.detect_sync_drift()
        return {
            "artifact_count": len(self._artifacts),
            "drift_issues": [
                {
                    "artifact_id": d.artifact_id,
                    "parent_span_id": d.parent_span_id,
                    "drift_ms": d.drift_ms,
                    "issue_type": d.issue_type,
                }
                for d in drifts
            ],
            "slices": [
                {
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                    "active_modalities": s.active_modalities,
                    "artifact_ids": [a.artifact_id for a in s.artifacts],
                    "ocr_text_summary": s.ocr_text_summary,
                }
                for s in buckets
            ],
        }
