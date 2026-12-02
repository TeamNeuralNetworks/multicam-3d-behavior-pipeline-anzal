"""Build the Graphify code graph with local parsers and clustering."""

import base64
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys


_VIEWER_INTEGRITY = "Ux6phic9PEHJ38YtrijhkzyJ8yQlH8i/+buBR8s3mAZOJrP1gwyvAcIYl3GWtpX1"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_root = root / ".graphify-local"
    output = output_root / "graphify-out"
    viewer = output / "vis-network.min.js"
    has_viewer = viewer.is_file()
    if has_viewer:
        digest = base64.b64encode(hashlib.sha384(viewer.read_bytes()).digest()).decode("ascii")
        if digest != _VIEWER_INTEGRITY:
            raise SystemExit("The cached Graphify browser library does not match the expected release.")
    command = [sys.executable, "-m", "graphify"]
    environment = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run(
        [*command, "extract", ".", "--code-only", "--force", "--max-workers", "1", "--out", str(output_root)],
        cwd=root, env=environment, check=True,
    )

    render_options = [] if has_viewer else ["--no-viz"]
    subprocess.run(
        [*command, "cluster-only", str(output_root), "--no-label", *render_options],
        cwd=root, env=environment, check=True,
    )
    if has_viewer:
        page = output / "graph.html"
        local_html, count = re.subn(
            r'<script src="https://unpkg\.com/vis-network@9\.1\.6/[^"]+"[^>]*></script>',
            '<script src="vis-network.min.js"></script>',
            page.read_text(encoding="utf-8"),
            count=1,
        )
        if count != 1:
            page.unlink()
            raise SystemExit("The installed Graphify exporter uses a different browser library.")
        page.write_text(local_html, encoding="utf-8")


if __name__ == "__main__":
    main()
