# tests/test_server.py
import pytest
from httpx import AsyncClient, ASGITransport
from server import app


@pytest.mark.asyncio
async def test_root_serves_html():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


@pytest.mark.asyncio
async def test_train_status_before_training():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/train/status")
    assert r.status_code == 200
    data = r.json()
    assert "step" in data and "total_steps" in data and "loss" in data


@pytest.mark.asyncio
async def test_list_checkpoints_empty():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/checkpoints")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
