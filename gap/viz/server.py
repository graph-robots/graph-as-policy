"""FastAPI application factory and static file serving."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import api


def frontend_dist_dir() -> Path:
    """Locate the built frontend bundle.

    The ``frontend/dist`` directory is checked into the repo and shipped
    as package data in the wheel (see the hatch force-include entry in
    pyproject.toml), so a path-relative lookup works both from a checkout
    and an installed package.
    """
    return Path(__file__).parent / "frontend" / "dist"


def create_app(
    root_dir: Path | None = None,
    skills: Path | None = None,
) -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(title="gap Workflow Visualizer")

    # CORS for dev mode (Vite dev server on different port).
    # Restrict to localhost origins so that — if a user ever runs this with
    # --host 0.0.0.0 — a malicious webpage cannot silently hit the API.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Configure API with paths
    api.configure(root_dir=root_dir, skills=skills)

    # Include API routes
    app.include_router(api.router)

    # The 3D replay (viser) runs on its own port. A browser that reaches this viewer through a
    # tunnel or a forwarded port cannot reach that one, so the replay is also served here, same
    # origin, under /replay3d/: its page over HTTP and its live connection over WebSocket.
    _add_replay_proxy(app)

    # Serve frontend static files
    frontend_dist = frontend_dist_dir()
    if frontend_dist.exists():
        # Serve index.html for the root and all non-API routes (SPA)
        @app.get("/")
        async def index():
            from fastapi.responses import FileResponse
            return FileResponse(frontend_dist / "index.html")

        app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")

        # Catch-all for SPA client-side routing
        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str):
            from fastapi.responses import FileResponse
            # Don't intercept API routes
            if full_path.startswith("api/"):
                from fastapi import HTTPException
                raise HTTPException(404)
            file_path = frontend_dist / full_path
            if file_path.exists() and file_path.is_file():
                return FileResponse(file_path)
            return FileResponse(frontend_dist / "index.html")

    return app


def _replay_upstream() -> str:
    """Where the running 3D replay listens (the port viser actually bound)."""
    from .replay3d import active_replay_port
    return f"127.0.0.1:{active_replay_port() or 8890}"


def _add_replay_proxy(app: FastAPI) -> None:
    import asyncio
    import urllib.request


    @app.get("/replay3d")
    @app.get("/replay3d/{path:path}")
    async def replay_http(request: Request, path: str = ""):
        url = f"http://{_replay_upstream()}/{path}"
        if request.url.query:
            url += "?" + request.url.query

        def fetch():
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.status, r.headers.get("content-type", "application/octet-stream"), r.read()

        try:
            status, ctype, body = await asyncio.to_thread(fetch)
        except Exception as e:  # replay not started yet, or stopped
            return Response(f"3D replay server not reachable: {e}", status_code=502, media_type="text/plain")
        return Response(body, status_code=status, media_type=ctype)

    @app.websocket("/replay3d")
    @app.websocket("/replay3d/{path:path}")
    async def replay_ws(ws: WebSocket, path: str = ""):
        import websockets

        protocols = [p.strip() for p in ws.headers.get("sec-websocket-protocol", "").split(",") if p.strip()]
        try:
            upstream = await websockets.connect(f"ws://{_replay_upstream()}/{path}", subprotocols=protocols or None,
                                                max_size=None, compression=None)
        except Exception:
            await ws.close(code=1011)
            return
        await ws.accept(subprotocol=upstream.subprotocol)

        async def down():  # replay server -> browser
            async for msg in upstream:
                if isinstance(msg, bytes):
                    await ws.send_bytes(msg)
                else:
                    await ws.send_text(msg)

        async def up():  # browser -> replay server
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    await upstream.send(m["bytes"])
                elif m.get("text") is not None:
                    await upstream.send(m["text"])

        tasks = [asyncio.create_task(down()), asyncio.create_task(up())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await upstream.close()
            try:
                await ws.close()
            except Exception:
                pass
