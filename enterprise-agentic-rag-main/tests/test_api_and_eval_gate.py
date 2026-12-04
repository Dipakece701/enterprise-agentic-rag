import json
from pathlib import Path
from fastapi.testclient import TestClient

from docintel.api.app import app


def test_api_ingest_query_and_eval_gate():
    golden_path = Path("data/golden_eval.json")
    payload = json.loads(golden_path.read_text(encoding="utf-8"))

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        ingest_res = client.post("/v1/ingest", json=payload["documents"])
        assert ingest_res.status_code == 200
        assert ingest_res.json()["documents_ingested"] == len(payload["documents"])

        query_res = client.post(
            "/v1/query",
            json={"tenant_id": "acme_corp", "query": "What encryption standard is used for PII?"},
        )
        assert query_res.status_code == 200
        body = query_res.json()
        assert body["groundedness_score"] > 0.5
        assert len(body["citations"]) >= 1

        eval_res = client.post("/v1/evaluate", json=payload["eval_samples"])
        assert eval_res.status_code == 200
        report = eval_res.json()
        assert report["passed"] is True
        assert report["context_recall_at_k"] >= 0.80

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "docintel_query_latency_seconds" in metrics_res.text
