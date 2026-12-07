"""
ingest_adapters.py
==================
Generalized multi-camera synchronization specifications, timestamp table
parsers, and flexible directory-depth trial discovery for heterogeneous
acquisition rigs.

Supported synchronization modes (``SyncSpec.mode``):
  - ``"bonsai_tsv"``    : Headerless 3-column whitespace-delimited files named
                          ``<Camera>-relative times.txt`` (Bonsai / Spinnaker).
  - ``"generic_table"`` : Headered or headerless CSV/TSV sidecar tables with
                          configurable delimiter, frame column, timestamp column,
                          and physical time unit (``s``, ``ms``, ``us``, ``ns``).
  - ``"video_only"``    : Container frame-count verification without external
                          timestamp sidecar files.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from behavior_pipeline.utils.path_utils import RESERVED_DIRECTORIES

logger = logging.getLogger(__name__)

VALID_SYNC_MODES: Tuple[str, ...] = ("bonsai_tsv", "generic_table", "video_only")
DEFAULT_VIDEO_EXTENSIONS: Tuple[str, ...] = (".avi", ".mp4", ".mkv", ".mov")
CANONICAL_SYNC_COLUMNS: List[str] = ["frame_index", "relative_time", "system_time"]

TIME_UNIT_SCALES: Dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "msec": 1e-3,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "us": 1e-6,
    "usec": 1e-6,
    "microsecond": 1e-6,
    "microseconds": 1e-6,
    "ns": 1e-9,
    "nsec": 1e-9,
    "nanosecond": 1e-9,
    "nanoseconds": 1e-9,
}

_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BONSAI_DT_RE = re.compile(r"^\d{2}-\d{2}-\d{4};\d{2}:\d{2}:\d{2}(?:\.\d+)?$")
_LEGACY_CAM_TOKEN_RE = re.compile(
    r"((?:Mirror)?(?:Side|Face|Front|Top|Bottom|Left|Right)Cam\d*|cam[-_]?\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SyncSpec:
    """Declarative camera synchronization adapter configuration.

    Parameters
    ----------
    mode:
        Synchronization backend: ``"bonsai_tsv"``, ``"generic_table"``, or
        ``"video_only"``.
    pattern:
        Optional filename template or glob pattern inside each trial directory.
        Supports ``{camera}`` (or ``{cam}`` / ``{camera_name}``) placeholders,
        for example ``"{camera}_timestamps.csv"`` or ``"{camera}*.tsv"``.
    delimiter:
        Optional column separator override (e.g., ``","``, ``"\\t"``). When
        ``None``, delimiter is inferred automatically from mode and file content.
    timestamp_col:
        Zero-based column index or header column name containing the wall-clock
        or hardware trigger timestamp.
    frame_col:
        Zero-based column index or header column name containing integer frame
        indices, or ``None`` to assign sequential ``0..N-1`` indices.
    time_unit:
        Unit of numeric timestamps prior to conversion into seconds:
        ``"s"``, ``"ms"``, ``"us"``, or ``"ns"``.
    tolerance_ms:
        Maximum permitted inter-camera temporal drift in milliseconds.
    """

    mode: str = "bonsai_tsv"
    pattern: str | None = None
    delimiter: str | None = None
    timestamp_col: int | str = 2
    frame_col: int | str | None = 0
    time_unit: str = "s"
    tolerance_ms: float = 2.0

    def __post_init__(self) -> None:
        norm_mode = str(self.mode).strip().lower()
        if norm_mode not in VALID_SYNC_MODES:
            raise ValueError(
                f"Unsupported SyncSpec.mode '{self.mode}'. "
                f"Valid modes: {VALID_SYNC_MODES}."
            )
        norm_unit = str(self.time_unit).strip().lower()
        if norm_unit not in TIME_UNIT_SCALES:
            raise ValueError(
                f"Unsupported SyncSpec.time_unit '{self.time_unit}'. "
                "Expected one of: 's', 'ms', 'us', 'ns'."
            )
        tol = float(self.tolerance_ms)
        if tol < 0.0:
            raise ValueError(
                f"SyncSpec.tolerance_ms must be non-negative; got {tol}."
            )
        object.__setattr__(self, "mode", norm_mode)
        object.__setattr__(self, "time_unit", norm_unit)
        object.__setattr__(self, "tolerance_ms", tol)

        if isinstance(self.timestamp_col, str):
            ts_str = self.timestamp_col.strip()
            if not ts_str:
                raise ValueError("SyncSpec.timestamp_col string must be non-empty.")
            object.__setattr__(self, "timestamp_col", int(ts_str) if ts_str.isdigit() else ts_str)
        else:
            ts_idx = int(self.timestamp_col)
            if ts_idx < 0:
                raise ValueError(f"SyncSpec.timestamp_col index must be >= 0; got {ts_idx}.")
            object.__setattr__(self, "timestamp_col", ts_idx)

        if self.frame_col is not None:
            if isinstance(self.frame_col, str):
                fc_str = self.frame_col.strip()
                if fc_str == "" or fc_str.lower() == "none":
                    object.__setattr__(self, "frame_col", None)
                elif fc_str.isdigit():
                    object.__setattr__(self, "frame_col", int(fc_str))
                else:
                    object.__setattr__(self, "frame_col", fc_str)
            else:
                fc_idx = int(self.frame_col)
                if fc_idx < 0:
                    raise ValueError(f"SyncSpec.frame_col index must be >= 0; got {fc_idx}.")
                object.__setattr__(self, "frame_col", fc_idx)

    @property
    def tolerance_s(self) -> float:
        """Return synchronization drift tolerance in seconds."""
        return self.tolerance_ms / 1000.0

    @property
    def unit_scale(self) -> float:
        """Return multiplicative factor converting configured time_unit to seconds."""
        return TIME_UNIT_SCALES[self.time_unit]

    def to_dict(self) -> dict[str, Any]:
        """Serialize SyncSpec to a dictionary suitable for config.yml."""
        return {
            "mode": self.mode,
            "pattern": self.pattern,
            "delimiter": self.delimiter,
            "timestamp_col": self.timestamp_col,
            "frame_col": self.frame_col,
            "time_unit": self.time_unit,
            "tolerance_ms": self.tolerance_ms,
        }

    @classmethod
    def from_cfg(cls, cfg: dict | SyncSpec | None) -> "SyncSpec":
        """Construct a ``SyncSpec`` from a parsed ``config.yml`` dictionary."""
        if cfg is None:
            return cls()
        if isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected dict or SyncSpec in SyncSpec.from_cfg, got {type(cfg).__name__}.")

        raw = cfg.get("sync")
        if raw is None:
            conv = cfg.get("conversion")
            if isinstance(conv, dict):
                raw = conv.get("sync")

        if raw is None:
            return cls()
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str):
            return cls(mode=raw)
        if not isinstance(raw, dict):
            raise ValueError(f"cfg['sync'] must be a mapping or mode string; got {type(raw).__name__}.")

        frame_col = raw["frame_col"] if "frame_col" in raw else 0
        timestamp_col = raw["timestamp_col"] if "timestamp_col" in raw else 2
        return cls(
            mode=raw.get("mode", "bonsai_tsv"),
            pattern=raw.get("pattern"),
            delimiter=raw.get("delimiter"),
            timestamp_col=timestamp_col,
            frame_col=frame_col,
            time_unit=raw.get("time_unit", "s"),
            tolerance_ms=float(raw.get("tolerance_ms", 2.0)),
        )

    def find_sidecar(
        self,
        trial_dir: Path,
        camera_name: str,
        cameras: Optional[Sequence[str]] = None,
    ) -> Path | None:
        """Locate the timestamp sidecar file for *camera_name* in *trial_dir*."""
        return find_sync_sidecar(trial_dir, camera_name, self, cameras=cameras)

    def parse_table(self, path: Path) -> pd.DataFrame:
        """Parse *path* into canonical ``[frame_index, relative_time, system_time]``."""
        return parse_sync_table(path, self)


def match_camera_from_stem(
    stem: str,
    camera_names: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Match a filename stem against configured *camera_names* using token boundaries.

    Checks longer camera names first so composite names (e.g. ``MirrorSideCam``)
    take precedence over substrings (e.g. ``SideCam``).
    """
    if camera_names:
        ordered = sorted((str(c) for c in camera_names if c), key=len, reverse=True)
        stem_lower = stem.lower()
        for cam in ordered:
            if stem_lower == cam.lower():
                return cam
        for cam in ordered:
            pattern = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(cam)}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            if pattern.search(stem):
                return cam
        return None

    match = _LEGACY_CAM_TOKEN_RE.search(stem)
    if match:
        token = match.group(1)
        if re.match(r"^cam[-_]?\d+$", token, re.IGNORECASE):
            return token.lower()
        return token
    return stem


def find_sync_sidecar(
    trial_dir: Path,
    camera_name: str,
    spec: SyncSpec,
    cameras: Optional[Sequence[str]] = None,
) -> Path | None:
    """Locate the synchronization sidecar file for *camera_name* inside *trial_dir*.

    Returns ``None`` when ``spec.mode == "video_only"`` or when no matching
    sidecar file exists on disk.
    """
    trial_path = Path(trial_dir)
    if spec.mode == "video_only" or not trial_path.is_dir():
        return None
    names = list(dict.fromkeys([*(cameras or []), camera_name]))

    def unique(paths) -> Path | None:
        matches = sorted(path for path in paths if path.is_file())
        if len(matches) > 1:
            raise ValueError(f"Multiple timestamp sidecars for {camera_name} in {trial_dir}: {matches}")
        return matches[0] if matches else None

    if spec.pattern:
        has_placeholder = any(
            tok in spec.pattern for tok in ("{camera}", "{cam}", "{camera_name}")
        )
        if has_placeholder:
            formatted = spec.pattern.format(
                camera=camera_name,
                cam=camera_name,
                camera_name=camera_name,
            )
            if any(ch in formatted for ch in ("*", "?", "[")):
                return unique(
                    candidate for candidate in trial_path.glob(formatted)
                    if candidate.name not in ("sync_drift_report.csv", "conversion_ledger.csv")
                    and match_camera_from_stem(candidate.stem, names) == camera_name
                )
            direct = trial_path / formatted
            if direct.is_file():
                return direct
            # Case-insensitive fallback in the same directory
            target_lower = formatted.lower()
            return unique(child for child in trial_path.iterdir() if child.name.lower() == target_lower)

        # Pattern without camera placeholder (e.g., "*_timestamps.csv")
        return unique(candidate for candidate in trial_path.glob(spec.pattern)
                      if candidate.name not in ("sync_drift_report.csv", "conversion_ledger.csv")
                      and match_camera_from_stem(candidate.stem, names) == camera_name)

    if spec.mode == "bonsai_tsv":
        exact = trial_path / f"{camera_name}-relative times.txt"
        if exact.is_file():
            return exact
        return unique(candidate for candidate in trial_path.glob("*-relative times.txt")
                      if match_camera_from_stem(candidate.stem, names) == camera_name)

    # Default candidate discovery for generic_table
    default_names = (
        f"{camera_name}_timestamps.csv",
        f"{camera_name}_timestamps.tsv",
        f"{camera_name}_timestamps.txt",
        f"{camera_name}-timestamps.csv",
        f"{camera_name}-timestamps.tsv",
        f"{camera_name}-timestamps.txt",
        f"{camera_name}_sync.csv",
        f"{camera_name}_sync.tsv",
        f"{camera_name}.csv",
        f"{camera_name}.tsv",
        f"{camera_name}-relative times.txt",
    )
    for fname in default_names:
        cand = trial_path / fname
        if cand.is_file():
            return cand

    ignored = {"sync_drift_report.csv", "conversion_ledger.csv"}
    return unique(child for child in trial_path.iterdir()
                  if child.name not in ignored and child.suffix.lower() in (".csv", ".tsv", ".txt")
                  and match_camera_from_stem(child.stem, names) == camera_name)


def _is_value_token(token: str) -> bool:
    """Return True if *token* looks like a numeric value or timestamp rather than a header label."""
    stripped = token.strip().strip('"').strip("'")
    if not stripped:
        return False
    try:
        float(stripped)
        return True
    except ValueError:
        pass
    if _BONSAI_DT_RE.match(stripped):
        return True
    if re.match(r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}", stripped):
        return True
    return False


def _convert_timestamp_series(series: pd.Series, scale: float, source_name: str) -> pd.Series:
    """Convert raw timestamp Series into float64 seconds."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        out = numeric.astype(float) * scale
    else:
        str_series = series.astype(str).str.strip()
        epoch = pd.Timestamp("1970-01-01")
        try:
            dt = pd.to_datetime(str_series, format="%d-%m-%Y;%H:%M:%S.%f")
            out = ((dt - epoch) / pd.Timedelta(seconds=1)).astype(float)
        except Exception:
            try:
                dt = pd.to_datetime(str_series)
                if getattr(dt.dt, "tz", None) is not None:
                    dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
                out = ((dt - epoch) / pd.Timedelta(seconds=1)).astype(float)
            except Exception as exc:
                raise ValueError(
                    f"Cannot interpret timestamp column in '{source_name}': {exc}"
                ) from exc

    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite timestamp values encountered in '{source_name}'.")
    return out


def parse_sync_table(path: Path, spec: SyncSpec) -> pd.DataFrame:
    """Parse a synchronization sidecar file into canonical seconds DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with exact columns ``["frame_index", "relative_time", "system_time"]``
        where ``frame_index`` is ``int64`` and both time columns are ``float64``
        expressed in seconds.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Timestamp file not found: {file_path}")

    if spec.mode == "video_only":
        raise ValueError("parse_sync_table cannot be invoked when SyncSpec.mode is 'video_only'.")

    if spec.mode == "bonsai_tsv":
        sep = spec.delimiter if spec.delimiter is not None else r"\s+"
        try:
            df = pd.read_csv(
                file_path,
                sep=sep,
                header=None,
                names=CANONICAL_SYNC_COLUMNS,
                dtype={
                    "frame_index": int,
                    "relative_time": float,
                    "system_time": str,
                },
                engine="python",
            )
        except Exception as exc:
            raise ValueError(
                f"Failed to parse timestamp file '{file_path.name}': {exc}"
            ) from exc

        if df.empty:
            raise ValueError(f"Timestamp file is empty: {file_path}")

        scale = spec.unit_scale
        sys_sec = _convert_timestamp_series(df["system_time"], scale, file_path.name)
        rel_sec = df["relative_time"].astype(float) * scale
        if not np.isfinite(rel_sec.to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite relative_time values in '{file_path.name}'.")

        return pd.DataFrame(
            {
                "frame_index": df["frame_index"].astype(int).to_numpy(),
                "relative_time": rel_sec.to_numpy(dtype=float),
                "system_time": sys_sec.to_numpy(dtype=float),
            }
        )

    # Mode: generic_table
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    data_lines = [
        ln.strip()
        for ln in raw_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not data_lines:
        raise ValueError(f"Timestamp file is empty: {file_path}")

    first_line = data_lines[0]
    if spec.delimiter is not None:
        sep = spec.delimiter
    elif "," in first_line:
        sep = ","
    elif "\t" in first_line:
        sep = "\t"
    elif ";" in first_line and not _BONSAI_DT_RE.search(first_line):
        sep = ";"
    else:
        sep = r"\s+"

    if isinstance(spec.timestamp_col, str) or isinstance(spec.frame_col, str):
        has_header = True
    else:
        tokens = (
            re.split(sep, first_line)
            if sep == r"\s+"
            else [tok for tok in first_line.split(sep)]
        )
        probe_indices = [int(spec.timestamp_col)]
        if isinstance(spec.frame_col, int):
            probe_indices.append(int(spec.frame_col))
        in_bounds = [idx for idx in probe_indices if idx < len(tokens)]
        if not in_bounds:
            raise ValueError(
                f"Configured column index exceeds column count ({len(tokens)}) in '{file_path.name}'."
            )
        has_header = any(not _is_value_token(tokens[idx]) for idx in in_bounds)

    read_kwargs: Dict[str, Any] = {
        "sep": sep,
        "header": 0 if has_header else None,
        "comment": "#",
        "skip_blank_lines": True,
    }
    if sep == r"\s+" or len(sep) > 1:
        read_kwargs["engine"] = "python"

    try:
        raw_df = pd.read_csv(file_path, **read_kwargs)
    except Exception as exc:
        raise ValueError(f"Failed to parse generic sync table '{file_path.name}': {exc}") from exc

    if raw_df.empty:
        raise ValueError(f"Timestamp file contains no data rows: {file_path}")

    if has_header:
        raw_df.columns = [str(c).strip() for c in raw_df.columns]

    # Extract timestamp series
    if isinstance(spec.timestamp_col, str):
        if spec.timestamp_col not in raw_df.columns:
            raise ValueError(
                f"Timestamp column '{spec.timestamp_col}' not found in '{file_path.name}'. "
                f"Available columns: {list(raw_df.columns)}."
            )
        ts_raw = raw_df[spec.timestamp_col]
    else:
        if spec.timestamp_col >= raw_df.shape[1]:
            raise ValueError(
                f"timestamp_col={spec.timestamp_col} out of bounds for '{file_path.name}' "
                f"with {raw_df.shape[1]} column(s)."
            )
        ts_raw = raw_df.iloc[:, spec.timestamp_col]

    scale = spec.unit_scale
    sys_sec = _convert_timestamp_series(ts_raw, scale, file_path.name)

    # Extract frame_index series
    if spec.frame_col is None:
        frame_idx = np.arange(len(raw_df), dtype=int)
    elif isinstance(spec.frame_col, str):
        if spec.frame_col not in raw_df.columns:
            raise ValueError(
                f"Frame column '{spec.frame_col}' not found in '{file_path.name}'. "
                f"Available columns: {list(raw_df.columns)}."
            )
        fc_num = pd.to_numeric(raw_df[spec.frame_col], errors="coerce")
        if not np.isfinite(fc_num).all() or (fc_num % 1 != 0).any() or (fc_num < 0).any():
            raise ValueError(f"Invalid frame_index values in '{file_path.name}'. Expected nonnegative integers.")
        frame_idx = fc_num.astype(int).to_numpy()
    else:
        if spec.frame_col >= raw_df.shape[1]:
            raise ValueError(
                f"frame_col={spec.frame_col} out of bounds for '{file_path.name}' "
                f"with {raw_df.shape[1]} column(s)."
            )
        fc_num = pd.to_numeric(raw_df.iloc[:, spec.frame_col], errors="coerce")
        if not np.isfinite(fc_num).all() or (fc_num % 1 != 0).any() or (fc_num < 0).any():
            raise ValueError(f"Invalid frame_index values in '{file_path.name}'. Expected nonnegative integers.")
        frame_idx = fc_num.astype(int).to_numpy()

    # Compute relative_time in seconds
    rel_arr: Optional[np.ndarray] = None
    if has_header and "relative_time" in raw_df.columns and spec.timestamp_col != "relative_time":
        rel_num = pd.to_numeric(raw_df["relative_time"], errors="coerce")
        if rel_num.notna().all():
            rel_arr = (rel_num.astype(float) * scale).to_numpy(dtype=float)
    elif (
        not has_header
        and raw_df.shape[1] >= 3
        and spec.frame_col == 0
        and spec.timestamp_col == 2
    ):
        rel_num = pd.to_numeric(raw_df.iloc[:, 1], errors="coerce")
        if rel_num.notna().all():
            rel_arr = (rel_num.astype(float) * scale).to_numpy(dtype=float)

    sys_arr = sys_sec.to_numpy(dtype=float)
    if rel_arr is None:
        rel_arr = sys_arr - float(sys_arr[0])

    return pd.DataFrame(
        {
            "frame_index": frame_idx,
            "relative_time": rel_arr,
            "system_time": sys_arr,
        }
    )


def load_camera_sync_table(
    trial_dir: Path,
    camera_name: str,
    spec: SyncSpec,
    cameras: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Locate and parse the synchronization sidecar for *camera_name* in *trial_dir*."""
    sidecar = find_sync_sidecar(trial_dir, camera_name, spec, cameras=cameras)
    if sidecar is None:
        if spec.mode == "bonsai_tsv" and not spec.pattern:
            expected = Path(trial_dir) / f"{camera_name}-relative times.txt"
            raise FileNotFoundError(
                f"Timestamp file not found for camera '{camera_name}': {expected}"
            )
        raise FileNotFoundError(
            f"Timestamp sidecar not found for camera '{camera_name}' in '{trial_dir}' "
            f"(mode={spec.mode!r}, pattern={spec.pattern!r})."
        )
    return parse_sync_table(sidecar, spec)


def _normalize_extensions(video_extensions: Iterable[str]) -> Tuple[str, ...]:
    normalized: List[str] = []
    for ext in video_extensions:
        clean = str(ext).strip().lower()
        if not clean:
            continue
        if not clean.startswith("."):
            clean = f".{clean}"
        if clean not in normalized:
            normalized.append(clean)
    return tuple(normalized) or DEFAULT_VIDEO_EXTENSIONS


def _allocate_namespace(root: Path, used_names: Dict[str, int]) -> str:
    base = root.name or "dropzone"
    count = used_names.get(base, 0)
    used_names[base] = count + 1
    return base if count == 0 else f"{base}_{count + 1}"


def discover_flexible_trials(
    source_roots: Union[Path, str, Sequence[Union[Path, str]]],
    video_extensions: tuple[str, ...] = DEFAULT_VIDEO_EXTENSIONS,
    require_date_hierarchy: bool = False,
    camera_names: list[str] | None = None,
) -> list[dict]:
    """Discover trial directories at arbitrary nesting depths under *source_roots*.

    Any directory containing one or more video files matching *video_extensions*
    (excluding pipeline-internal ``RESERVED_DIRECTORIES``) is treated as a trial
    directory, preserving its exact relative path for output mirroring under
    ``analysis_root``.

    Parameters
    ----------
    source_roots:
        Single root directory or sequence of root directories to scan.
    video_extensions:
        Video container suffixes to include (case-insensitive).
    require_date_hierarchy:
        When ``True``, requires the top-level directory beneath each source root
        to match ``YYYY-MM-DD``; non-conforming subtrees are logged and skipped.
    camera_names:
        Optional list of configured camera identifiers. When supplied, only
        video files whose stems match one of the configured cameras are matched.

    Returns
    -------
    list[dict]
        Ordered list of trial descriptors containing ``source_root``,
        ``namespace``, ``trial_dir``, ``relative_path``, ``target_rel_path``,
        ``trial_name``, ``video_files``, and ``cameras``.
    """
    if isinstance(source_roots, (str, Path)):
        roots = [Path(source_roots).resolve()]
    else:
        roots = [Path(r).resolve() for r in source_roots]

    if not roots:
        return []

    exts = _normalize_extensions(video_extensions)
    multi_source = len(roots) > 1
    used_names: Dict[str, int] = {}
    discovered: List[dict] = []

    for root in roots:
        namespace = _allocate_namespace(root, used_names)
        if not root.exists() or not root.is_dir():
            logger.warning("Source root does not exist or is not a directory: %s", root)
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in RESERVED_DIRECTORIES and not d.startswith(".")
            )
            curr_dir = Path(dirpath)
            rel_path = curr_dir.relative_to(root)

            matched_files: List[Path] = []
            cameras_map: Dict[str, Path] = {}

            for fname in sorted(filenames):
                if fname.startswith(".") or fname.startswith("bp_conv_"):
                    continue
                fpath = curr_dir / fname
                if fpath.suffix.lower() not in exts:
                    continue
                if camera_names:
                    cam = match_camera_from_stem(fpath.stem, camera_names)
                    if cam is None:
                        continue
                else:
                    cam = match_camera_from_stem(fpath.stem, None) or fpath.stem

                matched_files.append(fpath)
                if cam not in cameras_map:
                    cameras_map[cam] = fpath

            if not matched_files:
                continue

            if require_date_hierarchy:
                if rel_path == Path(".") or not _DATE_DIR_RE.match(rel_path.parts[0]):
                    offending = rel_path.parts[0] if rel_path.parts else curr_dir.name
                    logger.warning(
                        "[INGEST] Skipping %s -- top-level folder '%s' does not match "
                        "the required YYYY-MM-DD convention.",
                        curr_dir,
                        offending,
                    )
                    continue

            target_rel_path = (Path(namespace) / rel_path) if multi_source else rel_path
            discovered.append(
                {
                    "source_root": root,
                    "namespace": namespace,
                    "trial_dir": curr_dir,
                    "relative_path": rel_path,
                    "target_rel_path": target_rel_path,
                    "trial_name": curr_dir.name,
                    "video_files": matched_files,
                    "cameras": cameras_map,
                }
            )

    return discovered
