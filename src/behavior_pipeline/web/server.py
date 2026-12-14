"""Browser launch and shutdown policy for the local UI command."""

import base64
import ipaddress
import logging
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

from behavior_pipeline.compute.env_manager import _detect_wsl2
from behavior_pipeline.web.app import create_app

logger = logging.getLogger(__name__)
BROWSER_CLOSE_GRACE_SECONDS = 30.0


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _open_browser(url: str) -> None:
    if _detect_wsl2():
        # WSL can ask Windows to open its default browser even without a Linux desktop.
        quoted_url = url.replace("'", "''")
        command = f"Start-Process -ErrorAction Stop '{quoted_url}'"
        encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
        try:
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                 "-EncodedCommand", encoded],
                check=True, timeout=10, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        if webbrowser.open(url):
            return
    except (OSError, webbrowser.Error):
        pass
    logger.warning("Could not open the default browser. Open %s to use the Web UI.", url)


class UiServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, *, open_browser: bool, close_with_browser: bool):
        super().__init__(config)
        self.open_browser = open_browser
        self.close_with_browser = close_with_browser

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        if not self.started:
            return
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.config.host, self.config.host)
        if ":" in host:
            host = f"[{host}]"
        port = self.config.port or self.servers[0].sockets[0].getsockname()[1]
        url = f"http://{host}:{port}"
        logger.info("Behavior Pipeline Web UI is ready at %s", url)
        if self.open_browser:
            threading.Thread(target=_open_browser, args=(url,), daemon=True).start()

    async def on_tick(self, counter: int) -> bool:
        if await super().on_tick(counter):
            return True
        if not self.close_with_browser:
            return False
        state = self.config.app.state
        idle_since = state.browser_idle_since
        if idle_since is None or time.monotonic() - idle_since < BROWSER_CLOSE_GRACE_SECONDS:
            return False
        if self.server_state.tasks or state.jobs.has_active_workers():
            return False
        logger.info(
            "No browser tabs connected for %g seconds. Shutting down the Web UI.",
            BROWSER_CLOSE_GRACE_SECONDS,
        )
        return True


def run_ui(
    default_config: Optional[Path], host: str, port: int, open_browser: Optional[bool], keep_alive: bool,
) -> None:
    from behavior_pipeline.core.env import enforce_supported_platform

    enforce_supported_platform()
    local = _is_loopback(host)
    if open_browser is None:
        open_browser = local
    app = create_app(default_config=default_config)
    config = uvicorn.Config(
        app, host=host, port=port, log_level="info",
        ws_ping_interval=10.0, ws_ping_timeout=10.0,
    )
    UiServer(
        config, open_browser=open_browser, close_with_browser=local and open_browser and not keep_alive,
    ).run()
