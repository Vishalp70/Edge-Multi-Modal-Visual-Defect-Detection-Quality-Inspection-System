import numpy as np
import pytest
from src.inference.pipeline import EdgeInspectionPipeline


@pytest.fixture(scope="module")
def pipeline() -> EdgeInspectionPipeline:
    return EdgeInspectionPipeline()


def test_pipeline_contract_and_xai(pipeline: EdgeInspectionPipeline) -> None:
    dummy_frame = np.full((512, 512, 3), 140, dtype=np.uint8)
    result = pipeline.inspect(dummy_frame, include_images=True)

    assert result["status"] in {"PASS", "REJECT"}
    assert "anomaly_score" in result
    assert "visuals_b64" in result
    assert set(result["visuals_b64"].keys()) == {"original", "anomaly_heatmap", "cam_overlay"}


def test_sub_100ms_cpu_latency_sla(pipeline: EdgeInspectionPipeline) -> None:
    dummy_frame = np.random.randint(90, 180, (512, 512, 3), dtype=np.uint8)

    # Warmup passes
    for _ in range(5):
        pipeline.inspect(dummy_frame, include_images=False)

    latencies = [
        pipeline.inspect(dummy_frame, include_images=False)["latency_ms"]["total_ms"]
        for _ in range(20)
    ]
    p95_ms = float(np.percentile(latencies, 95))
    assert p95_ms < 100.0, f"p95 latency {p95_ms:.2f}ms exceeded 100ms edge SLA"
