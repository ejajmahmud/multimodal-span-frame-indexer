"""Multimodal Span Frame Indexer: synchronized timeline and spatial index for multimodal traces."""
from .core import (
    ArtifactModality,
    BoundingBox,
    MultimodalArtifact,
    MultimodalTimelineIndex,
    SyncDriftIssue,
    TimelineSlice,
)

__version__ = "0.1.0"
__all__ = [
    "ArtifactModality",
    "BoundingBox",
    "MultimodalArtifact",
    "MultimodalTimelineIndex",
    "SyncDriftIssue",
    "TimelineSlice",
]
