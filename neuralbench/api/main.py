"""FastAPI application serving NeuralBench APIs, WebSocket telemetry, and dashboard UI."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from neuralbench import __version__
from neuralbench.api.schemas import (
    BatchSweepRequest,
    ImportRunRequest,
    InferenceRequest,
    MatMulRequest,
    OccupancyRequest,
    TrainRequest,
)
from neuralbench.batch_bench import run_batch_sweep
from neuralbench.config import DASHBOARD_DIR
from neuralbench.hardware import get_hardware_profile, get_live_telemetry
from neuralbench.inference_bench import run_inference_optimization_benchmark
from neuralbench.kernel_lab import calculate_cuda_occupancy, list_kernels
from neuralbench.matmul_bench import run_matmul_benchmark
from neuralbench.roofline import get_roofline_catalog
from neuralbench.storage import get_store
from neuralbench.trainer import run_training_benchmark

app = FastAPI(
    title="NeuralBench API",
    description="GPU-Accelerated ML Benchmarking & Roofline Performance Engineering System",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    hw = get_hardware_profile()
    return {
        "status": "ok",
        "version": __version__,
        "execution_mode": hw["execution_mode"],
        "native_cpp_ready": bool(hw["toolchain"]["native_cpp"].get("available")),
        "native_cuda_ready": bool(hw["toolchain"]["native_cuda"].get("available")),
        "torch_cuda_available": bool(hw["torch"].get("cuda_available")),
    }


@app.get("/api/hardware")
async def hardware(recalibrate: bool = Query(default=False)) -> Dict[str, Any]:
    return await asyncio.to_thread(get_hardware_profile, recalibrate)


@app.get("/api/telemetry")
async def telemetry() -> Dict[str, Any]:
    return get_live_telemetry()


@app.get("/api/overview")
async def overview() -> Dict[str, Any]:
    hw = await asyncio.to_thread(get_hardware_profile, False)
    store = get_store()
    latest = store.latest_by_category()
    recent = store.list_runs(limit=8)
    return {
        "hardware": hw,
        "latest_by_category": latest,
        "recent_runs": recent,
        "roofline": get_roofline_catalog(hw["cpu_calibration"]),
    }


@app.get("/api/roofline")
async def roofline() -> Dict[str, Any]:
    hw = await asyncio.to_thread(get_hardware_profile, False)
    return get_roofline_catalog(hw["cpu_calibration"])


@app.get("/api/kernels")
async def kernels() -> Dict[str, Any]:
    return {"kernels": list_kernels()}


@app.post("/api/kernels/occupancy")
async def kernel_occupancy(req: OccupancyRequest) -> Dict[str, Any]:
    return calculate_cuda_occupancy(
        gpu_id=req.gpu_id,
        threads_per_block=req.threads_per_block,
        regs_per_thread=req.regs_per_thread,
        shared_mem_per_block_bytes=req.shared_mem_per_block_bytes,
        smem_stride_floats=req.smem_stride_floats,
    )


@app.post("/api/bench/matmul")
async def bench_matmul(req: MatMulRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            run_matmul_benchmark,
            m=req.m,
            n=req.n,
            k=req.k,
            include_naive=req.include_naive,
            repeats=req.repeats,
            activation=req.activation,
            save=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/bench/train")
async def bench_train(req: TrainRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            run_training_benchmark,
            dataset_name=req.dataset,
            arch=req.arch,
            epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            hidden_dim=req.hidden_dim,
            n_samples=req.n_samples,
            device_pref=req.device,
            use_amp=req.use_amp,
            include_numpy_baseline=req.include_numpy_baseline,
            save=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.websocket("/ws/train")
async def ws_train(websocket: WebSocket) -> None:
    """Stream live epoch-by-epoch training metrics over WebSocket."""
    await websocket.accept()
    try:
        raw = await websocket.receive_json()
        req = TrainRequest(**raw)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

        def on_progress(msg: Dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, msg)

        task = asyncio.create_task(
            asyncio.to_thread(
                run_training_benchmark,
                dataset_name=req.dataset,
                arch=req.arch,
                epochs=req.epochs,
                batch_size=req.batch_size,
                learning_rate=req.learning_rate,
                hidden_dim=req.hidden_dim,
                n_samples=req.n_samples,
                device_pref=req.device,
                use_amp=req.use_amp,
                include_numpy_baseline=req.include_numpy_baseline,
                progress_cb=on_progress,
                save=True,
            )
        )

        while not task.done():
            try:
                event = await asyncio.wait_for(queue.get(), timeout=0.2)
                await websocket.send_json(event)
            except asyncio.TimeoutError:
                continue

        while not queue.empty():
            await websocket.send_json(queue.get_nowait())

        result = await task
        await websocket.send_json({"type": "complete", "data": result})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass


@app.post("/api/bench/inference")
async def bench_inference(req: InferenceRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            run_inference_optimization_benchmark,
            arch=req.arch,
            dataset_name=req.dataset,
            hidden_dim=req.hidden_dim,
            batch_size=req.batch_size,
            warmup=req.warmup,
            iterations=req.iterations,
            save=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/bench/batch")
async def bench_batch(req: BatchSweepRequest) -> Dict[str, Any]:
    try:
        sizes = req.batch_sizes
        if sizes:
            sizes = sorted({max(1, min(1024, int(s))) for s in sizes})
        return await asyncio.to_thread(
            run_batch_sweep,
            arch=req.arch,
            dataset_name=req.dataset,
            hidden_dim=req.hidden_dim,
            batch_sizes=sizes,
            warmup=req.warmup,
            iterations=req.iterations,
            sla_p99_ms=req.sla_p99_ms,
            save=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/compare/import")
async def import_cuda_run(req: ImportRunRequest) -> Dict[str, Any]:
    """Import a real measured CUDA run JSON (e.g., from Colab T4/L4/A100) for CPU vs GPU compare."""
    saved = get_store().save_run(
        category="cuda_import",
        name=req.name,
        device=req.device,
        summary=req.summary,
        payload=req.payload,
        is_imported=True,
    )
    return saved


@app.get("/api/runs")
async def list_runs(
    category: Optional[str] = Query(default=None), limit: int = Query(default=50, ge=1, le=200)
) -> Dict[str, Any]:
    return {"runs": get_store().list_runs(category=category, limit=limit)}


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> Dict[str, Any]:
    run = get_store().get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@app.delete("/api/runs/{run_id}")
async def delete_run(run_id: str) -> Dict[str, Any]:
    ok = get_store().delete_run(run_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"deleted": run_id}


@app.get("/api/runs/{run_id}/export")
async def export_run(run_id: str, fmt: str = Query(default="json")):
    run = get_store().get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        payload = run["payload"]
        rows = (
            payload.get("results")
            or payload.get("variants")
            or payload.get("sweep")
            or payload.get("history")
            or []
        )
        if rows and isinstance(rows[0], dict):
            flat_keys = [k for k, v in rows[0].items() if not isinstance(v, (dict, list))]
            writer.writerow(flat_keys)
            for row in rows:
                writer.writerow([row.get(k, "") for k in flat_keys])
        else:
            writer.writerow(["key", "value"])
            for k, v in run["summary"].items():
                writer.writerow([k, v])
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="neuralbench_{run_id}.csv"'},
        )
    return JSONResponse(
        content=run,
        headers={"Content-Disposition": f'attachment; filename="neuralbench_{run_id}.json"'},
    )


if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


@app.get("/")
async def index():
    idx = DASHBOARD_DIR / "index.html"
    if not idx.exists():
        return {"message": "NeuralBench API is running. Dashboard files missing."}
    return FileResponse(str(idx))
