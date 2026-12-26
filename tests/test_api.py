"""FastAPI REST & WebSocket endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from neuralbench.api.main import app

client = TestClient(app)


def test_health_and_dashboard_served():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "execution_mode" in body

    page = client.get("/")
    assert page.status_code == 200
    assert "NeuralBench" in page.text


def test_hardware_roofline_telemetry_and_kernels():
    hw = client.get("/api/hardware").json()
    assert "cpu" in hw and "cpu_calibration" in hw

    tel = client.get("/api/telemetry").json()
    assert 0.0 <= tel["cpu_percent"] <= 100.0

    rf = client.get("/api/roofline").json()
    assert rf["host_cpu"]["is_measured"] is True
    assert all(g["is_measured"] is False for g in rf["reference_gpus"])

    ks = client.get("/api/kernels").json()
    assert len(ks["kernels"]) >= 7


def test_occupancy_endpoint():
    r = client.post(
        "/api/kernels/occupancy",
        json={
            "gpu_id": "h100_sxm",
            "threads_per_block": 256,
            "regs_per_thread": 32,
            "shared_mem_per_block_bytes": 16384,
            "smem_stride_floats": 33,
        },
    )
    assert r.status_code == 200
    assert r.json()["bank_conflict_analysis"]["conflict_ways"] == 1


def test_matmul_export_and_cleanup():
    r = client.post("/api/bench/matmul", json={"m": 128, "n": 128, "k": 128, "repeats": 2, "activation": "relu"})
    assert r.status_code == 200
    run_id = r.json()["run_id"]

    exp_csv = client.get(f"/api/runs/{run_id}/export?fmt=csv")
    assert exp_csv.status_code == 200
    assert "achieved_gflops" in exp_csv.text

    exp_json = client.get(f"/api/runs/{run_id}/export?fmt=json")
    assert exp_json.status_code == 200
    assert exp_json.json()["id"] == run_id

    del_res = client.delete(f"/api/runs/{run_id}")
    assert del_res.status_code == 200


def test_websocket_training_stream():
    with client.websocket_connect("/ws/train") as ws:
        ws.send_json({
            "dataset": "moons",
            "arch": "mlp",
            "epochs": 2,
            "batch_size": 64,
            "hidden_dim": 64,
            "n_samples": 320,
            "include_numpy_baseline": False,
        })
        events = []
        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] in ("complete", "error"):
                break
        assert events[-1]["type"] == "complete"
        assert sum(1 for e in events if e["type"] == "epoch") == 2
        run_id = events[-1]["data"].get("run_id")
        if run_id:
            client.delete(f"/api/runs/{run_id}")
