"""Prefix-Aware Cluster Router REST API (`server/routes/router.py`)."""

from __future__ import annotations

from dataclasses import asdict
from typing import List, Literal, Union

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from stoikov_kv.cluster_router import PrefixAwareClusterRouter

router = APIRouter(prefix="/router", tags=["cluster-router"])
_cluster_router = PrefixAwareClusterRouter()


class RegisterNodeRequest(BaseModel):
    node_id: str = Field(..., min_length=1, max_length=128)
    url: str = Field(..., min_length=1, max_length=512)
    role: Literal["both", "prefill", "decode"] = Field(default="both")
    gpu_name: str = Field(default="", max_length=128)
    vram_util: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    queue_depth: int = Field(default=0, ge=0, le=100000)


class HeartbeatRequest(BaseModel):
    node_id: str = Field(..., min_length=1, max_length=128)
    vram_util: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    queue_depth: int = Field(default=0, ge=0, le=100000)
    healthy: bool = Field(default=True)


class RouteRequest(BaseModel):
    prefix: Union[str, List[int]] = Field(..., max_length=16384)
    role: Literal["both", "prefill", "decode"] = Field(default="both")


@router.post("/nodes/register")
async def register_node(req: RegisterNodeRequest):
    try:
        node = _cluster_router.register_node(
            node_id=req.node_id,
            url=req.url,
            role=req.role,
            gpu_name=req.gpu_name,
            vram_util=req.vram_util,
            queue_depth=req.queue_depth,
        )
        return {"status": "registered", "node": asdict(node)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/nodes/heartbeat")
async def node_heartbeat(req: HeartbeatRequest):
    try:
        node = _cluster_router.heartbeat(
            node_id=req.node_id,
            vram_util=req.vram_util,
            queue_depth=req.queue_depth,
            healthy=req.healthy,
        )
        return {"status": "ok", "node": asdict(node)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/route")
async def route_request(req: RouteRequest):
    try:
        decision = _cluster_router.route(prefix=req.prefix, role=req.role)
        return asdict(decision)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/topology")
async def get_topology():
    return _cluster_router.topology()
