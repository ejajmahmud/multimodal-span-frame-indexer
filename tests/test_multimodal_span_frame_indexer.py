"""Unit tests for multimodal-span-frame-indexer."""
import io
import json
import unittest
from contextlib import redirect_stdout

from multimodal_span_frame_indexer import (
    ArtifactModality,
    BoundingBox,
    MultimodalArtifact,
    MultimodalTimelineIndex,
)
from multimodal_span_frame_indexer.cli import main


class TestMultimodalSpanFrameIndexer(unittest.TestCase):
    def test_range_and_point_queries(self) -> None:
        idx = MultimodalTimelineIndex()
        idx.add_artifact(MultimodalArtifact("a1", ArtifactModality.AUDIO, 10.0, 110.0))
        idx.add_artifact(MultimodalArtifact("v1", ArtifactModality.VIDEO_FRAME, 100.0, 140.0))
        idx.add_artifact(MultimodalArtifact("t1", ArtifactModality.TOOL_SPAN, 200.0, 300.0))
        at_105 = idx.query_at(105.0)
        self.assertEqual([a.artifact_id for a in at_105], ["a1", "v1"])
        only_vid = idx.query_range(0.0, 250.0, modalities=[ArtifactModality.VIDEO_FRAME])
        self.assertEqual([a.artifact_id for a in only_vid], ["v1"])

    def test_spatial_iou_query(self) -> None:
        idx = MultimodalTimelineIndex()
        idx.add_artifact(
            MultimodalArtifact(
                "ocr-btn",
                ArtifactModality.OCR_BOX,
                50.0,
                150.0,
                {"text": "Pay"},
                bbox=BoundingBox(100.0, 100.0, 100.0, 50.0),
            )
        )
        idx.add_artifact(
            MultimodalArtifact(
                "ocr-far",
                ArtifactModality.OCR_BOX,
                50.0,
                150.0,
                {"text": "Footer"},
                bbox=BoundingBox(500.0, 500.0, 100.0, 50.0),
            )
        )
        hits = idx.query_spatial(100.0, BoundingBox(110.0, 105.0, 90.0, 45.0), min_iou=0.5)
        self.assertEqual([h.artifact_id for h in hits], ["ocr-btn"])

    def test_sync_drift_detection(self) -> None:
        idx = MultimodalTimelineIndex(drift_tolerance_ms=30.0)
        idx.add_artifact(MultimodalArtifact("span-1", ArtifactModality.LLM_SPAN, 100.0, 300.0))
        idx.add_artifact(MultimodalArtifact("aud-late", ArtifactModality.AUDIO, 120.0, 380.0, parent_span_id="span-1"))
        idx.add_artifact(MultimodalArtifact("aud-orphan", ArtifactModality.AUDIO, 120.0, 150.0, parent_span_id="missing"))
        issues = idx.detect_sync_drift()
        self.assertEqual(len(issues), 2)
        types = {i.artifact_id: i.issue_type for i in issues}
        self.assertEqual(types["aud-late"], "clock_window_drift")
        self.assertEqual(types["aud-orphan"], "missing_parent_span")

    def test_align_to_spans_and_buckets(self) -> None:
        idx = MultimodalTimelineIndex(drift_tolerance_ms=25.0)
        idx.add_artifact(MultimodalArtifact("sp-1", ArtifactModality.LLM_SPAN, 0.0, 200.0))
        idx.add_artifact(MultimodalArtifact("ocr-1", ArtifactModality.OCR_BOX, 40.0, 80.0, {"text": "Hello"}))
        aligned = idx.align_to_spans()
        self.assertEqual([a.artifact_id for a in aligned["sp-1"]], ["ocr-1"])
        buckets = idx.build_buckets(bucket_ms=100.0)
        self.assertEqual(len(buckets), 2)
        self.assertEqual(buckets[0].ocr_text_summary, "Hello")

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            BoundingBox(0, 0, -1, 10)
        with self.assertRaises(ValueError):
            MultimodalArtifact("bad", ArtifactModality.AUDIO, 200.0, 100.0)
        with self.assertRaises(ValueError):
            MultimodalArtifact("bad2", ArtifactModality.AUDIO, 0.0, 10.0, confidence=1.5)
        with self.assertRaises(ValueError):
            MultimodalTimelineIndex().build_buckets(bucket_ms=0.0)

    def test_cli_main(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--bucket-ms", "200"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["artifact_count"], 5)
        self.assertEqual(payload["drift_issues"], [])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--bucket-ms", "0"]), 1)
