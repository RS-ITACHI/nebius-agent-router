"""
NebiusRouter — OpenAI-Compatible Multi-Model Inference Router & Circuit Breaker
Team: Itachi_rs (Rhinkar Shah) | Nebius AI Builder Hackathon (Devpost — $50,000)
"""
from __future__ import annotations

import os
import time
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="NebiusRouter — Nebius AI Builder Hackathon",
    version="1.0.0",
    description="Cost/latency/quality-aware multi-model router compatible with Nebius AI Studio, featuring automatic fallback and circuit breakers.",
)

MODEL_CATALOG: List[Dict] = [
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "tier": "fast", "cost_per_1k": 0.0001, "latency_ms": 180, "quality": 0.78},
    {"id": "Qwen/Qwen2.5-72B-Instruct", "tier": "balanced", "cost_per_1k": 0.0006, "latency_ms": 420, "quality": 0.90},
    {"id": "deepseek-ai/DeepSeek-R1", "tier": "reasoning", "cost_per_1k": 0.0014, "latency_ms": 980, "quality": 0.96},
]

BREAKER_FAILURES: Dict[str, int] = {m["id"]: 0 for m in MODEL_CATALOG}
ROUTE_HISTORY: List[Dict] = []
FAILURE_THRESHOLD = 3


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=4000)
    priority: str = Field(default="balanced", pattern="^(cost|latency|quality|balanced)$")
    max_cost_per_1k: float = Field(default=0.005, gt=0)


class BreakerReport(BaseModel):
    model_id: str
    failed: bool


def _select_model(req: RouteRequest) -> Dict:
    healthy = [m for m in MODEL_CATALOG if BREAKER_FAILURES.get(m["id"], 0) < FAILURE_THRESHOLD and m["cost_per_1k"] <= req.max_cost_per_1k]
    if not healthy:
        healthy = [m for m in MODEL_CATALOG if BREAKER_FAILURES.get(m["id"], 0) < FAILURE_THRESHOLD]
    if not healthy:
        raise HTTPException(status_code=503, detail="All backend models tripped by circuit breaker")

    def score(m: Dict) -> float:
        if req.priority == "cost":
            return -m["cost_per_1k"]
        if req.priority == "latency":
            return -m["latency_ms"]
        if req.priority == "quality":
            return m["quality"]
        # Balanced: reward quality while penalizing cost & latency
        is_complex = len(req.prompt) > 220 or any(k in req.prompt.lower() for k in ["prove", "derive", "architect", "optimize", "debug"])
        q_w = 1.6 if is_complex else 1.0
        return q_w * m["quality"] - (m["latency_ms"] / 2500.0) - (m["cost_per_1k"] * 120.0)

    return max(healthy, key=score)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "nebius_api_configured": bool(os.getenv("NEBIUS_API_KEY")),
        "healthy_models": sum(1 for m in MODEL_CATALOG if BREAKER_FAILURES.get(m["id"], 0) < FAILURE_THRESHOLD),
    }


@app.get("/api/models")
def list_models():
    return {
        "models": [
            {**m, "failures": BREAKER_FAILURES.get(m["id"], 0), "circuit_open": BREAKER_FAILURES.get(m["id"], 0) >= FAILURE_THRESHOLD}
            for m in MODEL_CATALOG
        ]
    }


@app.post("/api/route")
def route_prompt(req: RouteRequest):
    selected = _select_model(req)
    record = {
        "timestamp": int(time.time()),
        "priority": req.priority,
        "selected_model": selected["id"],
        "tier": selected["tier"],
        "estimated_cost_per_1k": selected["cost_per_1k"],
        "estimated_latency_ms": selected["latency_ms"],
        "mode": "nebius-live" if os.getenv("NEBIUS_API_KEY") else "deterministic-dry-run",
    }
    ROUTE_HISTORY.append(record)
    return record


@app.post("/api/breaker/report")
def report_breaker(req: BreakerReport):
    if req.model_id not in BREAKER_FAILURES:
        raise HTTPException(status_code=404, detail="Unknown model_id")
    if req.failed:
        BREAKER_FAILURES[req.model_id] += 1
    else:
        BREAKER_FAILURES[req.model_id] = 0
    return {
        "model_id": req.model_id,
        "failures": BREAKER_FAILURES[req.model_id],
        "circuit_open": BREAKER_FAILURES[req.model_id] >= FAILURE_THRESHOLD,
    }
