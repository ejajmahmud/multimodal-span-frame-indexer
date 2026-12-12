"""CLI entrypoint for multimodal-span-frame-indexer."""
import argparse
import json
import sys
from typing import List, Optional

from .core import ArtifactModality, BoundingBox, MultimodalArtifact, MultimodalTimelineIndex


def _build_demo_index(drift_tolerance_ms: float) -> MultimodalTimelineIndex:
    idx = MultimodalTimelineIndex(drift_tolerance_ms=drift_tolerance_ms)
    idx.add_many(
        [
            MultimodalArtifact("llm-1", ArtifactModality.LLM_SPAN, 0.0, 500.0, {"model": "gemini-2.5-pro"}),
            MultimodalArtifact("aud-1", ArtifactModality.AUDIO, 20.0, 320.0, {"rms": 0.18}, parent_span_id="llm-1"),
            MultimodalArtifact("vid-1", ArtifactModality.VIDEO_FRAME, 100.0, 133.0, {"keyframe": 1}, parent_span_id="llm-1"),
            MultimodalArtifact(
                "ocr-1",
                ArtifactModality.OCR_BOX,
                100.0,
                133.0,
                {"text": "Confirm Checkout"},
                bbox=BoundingBox(50.0, 120.0, 180.0, 42.0),
                parent_span_id="llm-1",
            ),
            MultimodalArtifact("tool-1", ArtifactModality.TOOL_SPAN, 350.0, 480.0, {"tool": "click_button"}, parent_span_id="llm-1"),
        ]
    )
    return idx


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multimodal-span-frame-indexer",
        description="Synchronize audio, video, OCR, and LLM tool spans onto a debug timeline.",
    )
    parser.add_argument("--bucket-ms", type=float, default=250.0, help="Timeline bucket width in ms")
    parser.add_argument("--drift-tolerance-ms", type=float, default=50.0, help="Max parent span drift in ms")
    args = parser.parse_args(argv)

    if args.bucket_ms <= 0 or args.drift_tolerance_ms < 0:
        print(json.dumps({"error": "bucket-ms must be > 0 and drift-tolerance-ms >= 0"}))
        return 1

    idx = _build_demo_index(args.drift_tolerance_ms)
    print(json.dumps(idx.export_timeline_json(bucket_ms=args.bucket_ms), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
