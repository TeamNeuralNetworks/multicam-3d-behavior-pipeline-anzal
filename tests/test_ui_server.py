import asyncio
import base64
import threading
import time
from contextlib import contextmanager

import uvicorn
import websockets

from behavior_pipeline.web import server as ui_server
from behavior_pipeline.web.app import create_app


@contextmanager
def running_ui(tmp_path, monkeypatch, *, close_with_browser=True):
    app = create_app(db_path=tmp_path / "web.db")
    opened_urls = []
    monkeypatch.setattr(ui_server, "_open_browser", opened_urls.append)
    monkeypatch.setattr(ui_server, "BROWSER_CLOSE_GRACE_SECONDS", 0.5)
    server = ui_server.UiServer(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning",
            ws_ping_interval=0.1, ws_ping_timeout=0.1,
        ),
        open_browser=close_with_browser,
        close_with_browser=close_with_browser,
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not server.started or (close_with_browser and not opened_urls):
            assert thread.is_alive() and time.monotonic() < deadline, "Server did not start"
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        assert opened_urls == ([f"http://127.0.0.1:{port}"] if close_with_browser else [])
        yield app, thread, f"ws://127.0.0.1:{port}/ws/events"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_last_browser_disconnect_allows_refresh_before_shutdown(tmp_path, monkeypatch):
    with running_ui(tmp_path, monkeypatch) as (app, thread, url):
        async def verify():
            async with websockets.connect(url) as first:
                await first.recv()
                async with websockets.connect(url) as second:
                    await second.recv()
                    assert app.state.browser_connections == 2
                    await first.close()
                    await asyncio.sleep(0.6)
                    assert thread.is_alive()
                    assert app.state.browser_idle_since is None

            async with websockets.connect(url) as refreshed:
                await refreshed.recv()
                await asyncio.sleep(0.6)
                assert thread.is_alive()
                assert app.state.browser_idle_since is None

        asyncio.run(verify())
        thread.join(timeout=0.2)
        assert thread.is_alive()
        thread.join(timeout=3)
        assert not thread.is_alive()


def test_automatic_shutdown_waits_for_active_work(tmp_path, monkeypatch):
    release = threading.Event()
    with running_ui(tmp_path, monkeypatch) as (app, thread, url):
        try:
            job = app.state.jobs.start_callable_job(
                kind="test:worker", description="Test worker",
                target_fn=lambda _log, _cancel: {"finished": release.wait(timeout=5)},
            )

            async def visit():
                async with websockets.connect(url) as browser:
                    await browser.recv()

            asyncio.run(visit())
            thread.join(timeout=0.7)
            assert thread.is_alive()
        finally:
            release.set()
        thread.join(timeout=3)
        assert not thread.is_alive()
        assert app.state.db.get_job(job["id"])["summary"]["finished"]


def test_headless_server_stays_running_after_browser_disconnect(tmp_path, monkeypatch):
    with running_ui(tmp_path, monkeypatch, close_with_browser=False) as (_app, thread, url):
        async def visit():
            async with websockets.connect(url) as browser:
                await browser.recv()

        asyncio.run(visit())
        thread.join(timeout=0.7)
        assert thread.is_alive()


def test_wsl_browser_launch_uses_windows_default(monkeypatch):
    monkeypatch.setattr(ui_server, "_detect_wsl2", lambda: True)
    commands = []
    monkeypatch.setattr(ui_server.subprocess, "run", lambda args, **_kwargs: commands.append(args))
    url = "http://127.0.0.1:8765"
    ui_server._open_browser(url)
    assert commands[0][0] == "powershell.exe"
    assert base64.b64decode(commands[0][-1]).decode("utf-16-le") == f"Start-Process -ErrorAction Stop '{url}'"
