"""
ingest_adapters.py
==================
Generalized multi-camera synchronization specifications, timestamp table
parsers, and flexible directory-depth trial discovery for heterogeneous
acquisition rigs.

Supported synchronization modes (``SyncSpec.mode``):
  - ``"aol_tsv"``       : Headerless 3-column tab/whitespace-delimited files named
                          ``<Camera>-relative times.txt`` (AOL / Spinnaker rigs,
                          ``DD-MM-YYYY;HH:MM:SS.ffff`` or numeric seconds).
  - ``"bonsai_tsv"``    : Legacy alias for 3-column ``<Camera>-relative times.txt``
                          timestamp sidecars.
  - ``"generic_table"`` : Headered or headerless TXT/CSV/TSV sidecar tables with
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

VALID_SYNC_MODES: Tuple[str, ...] = ("aol_tsv", "bonsai_tsv", "generic_table", "video_only")
DEFAULT_VIDEO_EXTENSIONS: Tuple[str, ...] = (".avi", ".mp4", ".mkv", ".mov")
CANONICAL_SYNC_COLUMNS: List[str] = ["frame_index", "relative_time", "system_time"]
IGNORED_SYNC_FILENAMES: frozenset[str] = frozenset(
    {
        "sync_drift_report.csv",
        "conversion_ledger.csv",
        "ssim_report.csv",
        "collecteddata.csv",
    }
)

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
_BONSAI_DT_SUB_RE = re.compile(r"\d{2}-\d{2}-\d{4};\d{2}:\d{2}:\d{2}(?:\.\d+)?")
_ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$")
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
        if timestamp_col is None:
            timestamp_col = 2
        raw_tol = raw.get("tolerance_ms")
        raw_unit = raw.get("time_unit")
        return cls(
            mode=raw.get("mode") or "bonsai_tsv",
            pattern=raw.get("pattern"),
            delimiter=raw.get("delimiter"),
            timestamp_col=timestamp_col,
            frame_col=frame_col,
            time_unit=raw_unit if raw_unit else "s",
            tolerance_ms=float(2.0 if raw_tol is None else raw_tol),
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

    def _is_ignored_sidecar(candidate: Path) -> bool:
        lower = candidate.name.lower()
        return (
            candidate.name.startswith(".")
            or lower in IGNORED_SYNC_FILENAMES
            or lower.startswith("collecteddata_")
        )

    def unique(paths) -> Path | None:
        matches = sorted(path for path in paths if path.is_file() and not _is_ignored_sidecar(path))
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
                    if not _is_ignored_sidecar(candidate)
                    and match_camera_from_stem(candidate.stem, names) == camera_name
                )
            direct = trial_path / formatted
            if direct.is_file() and not _is_ignored_sidecar(direct):
                return direct
            # Case-insensitive fallback in the same directory
            target_lower = formatted.lower()
            return unique(child for child in trial_path.iterdir() if child.name.lower() == target_lower)

        # Pattern without camera placeholder (e.g., "*_timestamps.csv")
        return unique(candidate for candidate in trial_path.glob(spec.pattern)
                      if not _is_ignored_sidecar(candidate)
                      and match_camera_from_stem(candidate.stem, names) == camera_name)

    if spec.mode in ("aol_tsv", "bonsai_tsv"):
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
        if cand.is_file() and not _is_ignored_sidecar(cand):
            return cand

    return unique(child for child in trial_path.iterdir()
                  if not _is_ignored_sidecar(child) and child.suffix.lower() in (".csv", ".tsv", ".txt")
                  and match_camera_from_stem(child.stem, names) == camera_name)


_TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}:\d{2}(?:\.\d+)?$")
_DATE_TIME_GENERAL_RE = re.compile(
    r"^(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})[T;\s]\d{1,2}:\d{2}:\d{2}(?:\.\d+)?"
)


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
    if _BONSAI_DT_RE.match(stripped) or _TIME_ONLY_RE.match(stripped) or _DATE_TIME_GENERAL_RE.match(stripped):
        return True
    return False


def _convert_timestamp_series(series: pd.Series, scale: float, source_name: str) -> pd.Series:
    """Convert raw timestamp Series into float64 seconds (handling time-only midnight rollover)."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        out = numeric.astype(float) * scale
    else:
        str_series = series.astype(str).str.strip()
        first_val = str_series.iloc[0] if len(str_series) else ""
        if first_val and all(_TIME_ONLY_RE.match(v) for v in str_series):
            # Time-only HH:MM:SS(.ffff) strings: parse seconds since midnight and unwrap midnight rollover.
            td = pd.to_timedelta(str_series)
            secs = (td / pd.Timedelta(seconds=1)).to_numpy(dtype=float, copy=True)
            if len(secs) > 1:
                jumps = np.where(np.diff(secs) < -43200.0, 86400.0, 0.0)
                secs[1:] += np.cumsum(jumps)
            out = pd.Series(secs, index=series.index, dtype=float)
        else:
            epoch = pd.Timestamp("1970-01-01")
            is_dmy = bool(re.match(r"^\d{2}[-/]\d{2}[-/]\d{4}[;\s]", first_val))
            dt = None
            if ";" in first_val:
                for fmt in ("%d-%m-%Y;%H:%M:%S.%f", "%d-%m-%Y;%H:%M:%S"):
                    try:
                        dt = pd.to_datetime(str_series, format=fmt)
                        break
                    except Exception:
                        pass
                if dt is None:
                    try:
                        normalized = str_series.str.replace(";", " ", n=1, regex=False)
                        dt = pd.to_datetime(normalized, dayfirst=is_dmy, format="mixed")
                    except Exception:
                        dt = None
            if dt is None:
                try:
                    dt = pd.to_datetime(str_series, dayfirst=is_dmy, format="mixed")
                except TypeError:
                    dt = pd.to_datetime(str_series, dayfirst=is_dmy)
                except Exception as exc:
                    raise ValueError(
                        f"Cannot interpret timestamp column in '{source_name}': {exc}"
                    ) from exc
            if getattr(dt.dt, "tz", None) is not None:
                dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
            out = ((dt - epoch) / pd.Timedelta(seconds=1)).astype(float)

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

    if spec.mode in ("aol_tsv", "bonsai_tsv") and spec.delimiter is None and spec.frame_col == 0 and spec.timestamp_col == 2:
        sep = r"\s+"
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
        rel_raw = df["relative_time"].astype(float)
        rel_scale = scale
        if (
            spec.time_unit == "s"
            and len(df) >= 2
            and _BONSAI_DT_RE.match(str(df["system_time"].iloc[0]).strip())
        ):
            sys_diffs = np.diff(sys_sec.to_numpy(dtype=float))
            rel_diffs = np.diff(rel_raw.to_numpy(dtype=float))
            pos_sys = sys_diffs[sys_diffs > 0]
            pos_rel = rel_diffs[rel_diffs > 0]
            if len(pos_sys) > 0 and len(pos_rel) > 0:
                ratio = float(np.median(pos_rel) / np.median(pos_sys))
                if 500.0 <= ratio <= 2000.0:
                    rel_scale = 1e-3
        rel_sec = rel_raw * rel_scale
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
    masked_first = _BONSAI_DT_SUB_RE.sub("__AOL_DT__", first_line)
    if spec.delimiter is not None:
        if spec.delimiter in ("\\t", "tab"):
            sep = "\t"
        elif spec.delimiter in ("space", "whitespace", r"\s+"):
            sep = r"\s+"
        else:
            sep = spec.delimiter
    elif "," in masked_first:
        sep = ","
    elif "\t" in masked_first:
        sep = "\t"
    elif ";" in masked_first:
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
    if rel_arr is not None and len(sys_arr) >= 2:
        sys_span = float(sys_arr[-1] - sys_arr[0])
        rel_span = float(rel_arr[-1] - rel_arr[0])
        if sys_span > 0 and rel_span > 0:
            ratio = rel_span / sys_span
            for factor in (1e3, 1e6, 1e9):
                if 0.5 * factor <= ratio <= 2.0 * factor:
                    rel_arr = rel_arr / factor
                    break
    if rel_arr is None:
        rel_arr = sys_arr - float(sys_arr[0])

    return pd.DataFrame(
        {
            "frame_index": frame_idx,
            "relative_time": rel_arr,
            "system_time": sys_arr,
        }
    )


def _normalize_delimiter_choice(delimiter: Optional[str]) -> Tuple[Optional[str], str]:
    """Normalize a user-supplied delimiter override into ``(sep, key)``."""
    if delimiter is None:
        return None, "auto"
    raw = str(delimiter)
    stripped = raw.strip().lower()
    if stripped in ("", "auto"):
        return None, "auto"
    if raw == "\t" or stripped in ("\\t", "tab"):
        return "\t", "tab"
    if raw == "," or stripped == "comma":
        return ",", "comma"
    if raw == ";" or stripped == "semicolon":
        return ";", "semicolon"
    if raw == " " or stripped in ("space", "whitespace", r"\s+"):
        return r"\s+", "space"
    return raw, "custom"


def _delimiter_human_label(delim_key: str, sep: str) -> str:
    labels = {
        "tab": "Tab (\\t)",
        "comma": "Comma (,)",
        "space": "Space / Whitespace",
        "semicolon": "Semicolon (;)",
    }
    return labels.get(delim_key, f"Custom ({sep})")


def _split_line_with_sep(line: str, sep: str) -> List[str]:
    if sep == r"\s+":
        parts = re.split(r"\s+", line.strip())
    else:
        parts = line.split(sep)
    return [p.strip().strip('"').strip("'") for p in parts]


def _infer_numeric_time_unit(values: Sequence[float]) -> Tuple[str, Optional[float]]:
    """Infer physical time unit ('s', 'ms', 'us', 'ns') and FPS from numeric timestamps."""
    if len(values) < 2:
        return "s", None
    arr = np.asarray(values, dtype=float)
    diffs = np.diff(arr)
    pos = diffs[np.isfinite(diffs) & (diffs > 0)]
    if len(pos) == 0:
        return "s", None
    dt_raw = float(np.median(pos))
    if dt_raw <= 0.5:
        unit, scale = "s", 1.0
    elif dt_raw <= 500.0:
        unit, scale = "ms", 1e-3
    elif dt_raw <= 500_000.0:
        unit, scale = "us", 1e-6
    else:
        unit, scale = "ns", 1e-9
    dt_s = dt_raw * scale
    fps = round(1.0 / dt_s, 2) if dt_s > 0 else None
    return unit, fps


def detect_sync_file_format(
    file_path: Union[Path, str],
    *,
    delimiter: Optional[str] = None,
    frame_col: Union[int, str, None] = "auto",
    timestamp_col: Union[int, str, None] = "auto",
    time_unit: Optional[str] = None,
    pattern: Optional[str] = None,
) -> Dict[str, Any]:
    """Auto-detect delimiter, header, 1-based column layout, and timestamp format of a sample sidecar file."""
    fpath = Path(file_path)
    if not fpath.is_file():
        raise FileNotFoundError(f"Timestamp file not found: {fpath}")

    sample_lines: List[str] = []
    with fpath.open("r", encoding="utf-8", errors="replace") as fh:
        for _ in range(80):
            line = fh.readline()
            if not line:
                break
            clean = line.strip()
            if clean and not clean.startswith("#"):
                sample_lines.append(clean)
            if len(sample_lines) >= 25:
                break

    if not sample_lines:
        return {
            "file_path": str(fpath),
            "file_name": fpath.name,
            "parse_ok": False,
            "parse_error": "File is empty.",
            "columns": [],
            "preview_rows": [],
        }

    override_sep, override_key = _normalize_delimiter_choice(delimiter)
    if override_sep is not None:
        sep, delim_key = override_sep, override_key
    else:
        probe_lines = sample_lines[: min(10, len(sample_lines))]
        masked_lines = [_BONSAI_DT_SUB_RE.sub("__AOL_DT__", ln) for ln in probe_lines]
        sep, delim_key = r"\s+", "space"
        for cand_sep, cand_key in (("\t", "tab"), (",", "comma"), (";", "semicolon"), (r"\s+", "space")):
            if cand_key in ("tab", "comma", "semicolon"):
                if not all(cand_sep in ml for ml in masked_lines):
                    continue
                counts = [len(ml.split(cand_sep)) for ml in masked_lines]
            else:
                counts = [len(re.split(r"\s+", ml.strip())) for ml in masked_lines]
            if counts and counts[0] >= 2 and len(set(counts)) == 1:
                sep, delim_key = cand_sep, cand_key
                break
        else:
            if fpath.suffix.lower() == ".csv":
                sep, delim_key = ",", "comma"
            elif "\t" in masked_lines[0]:
                sep, delim_key = "\t", "tab"

    rows = [_split_line_with_sep(ln, sep) for ln in sample_lines]
    ncols = max((len(r) for r in rows[:10]), default=1)
    norm_rows = [r + [""] * (ncols - len(r)) if len(r) < ncols else r[:ncols] for r in rows]

    has_header = False
    if len(norm_rows) >= 2:
        first_non_val = any(cell and not _is_value_token(cell) for cell in norm_rows[0])
        second_has_val = any(_is_value_token(cell) for cell in norm_rows[1])
        has_header = bool(first_non_val and second_has_val)

    headers = norm_rows[0] if has_header else []
    data_rows = norm_rows[1:] if has_header else norm_rows

    columns_meta: List[Dict[str, Any]] = []
    for idx in range(ncols):
        col_vals = [r[idx] for r in data_rows if idx < len(r) and r[idx] != ""]
        kind = "text"
        starts_at: Optional[int] = None
        if col_vals and all(_BONSAI_DT_RE.match(v) for v in col_vals):
            kind = "aol_datetime"
        elif col_vals and all(_ISO_DT_RE.match(v) for v in col_vals):
            kind = "iso_datetime"
        elif col_vals:
            parsed_nums: List[float] = []
            all_num = True
            for v in col_vals:
                try:
                    num = float(v)
                    if not np.isfinite(num):
                        all_num = False
                        break
                    parsed_nums.append(num)
                except ValueError:
                    all_num = False
                    break
            if all_num and parsed_nums:
                all_int = all(v >= 0 and float(v).is_integer() for v in parsed_nums)
                diffs = np.diff(parsed_nums) if len(parsed_nums) >= 2 else np.array([1.0])
                if (
                    all_int
                    and int(parsed_nums[0]) in (0, 1)
                    and bool(np.all((diffs >= 1) & (diffs <= 5)))
                ):
                    kind = "frame_index"
                    starts_at = int(parsed_nums[0])
                else:
                    kind = "numeric"

        hdr = headers[idx] if has_header and idx < len(headers) and headers[idx] else None
        columns_meta.append(
            {
                "index_0": idx,
                "number_1": idx + 1,
                "header": hdr,
                "label": f"Column {idx + 1} ({hdr})" if hdr else f"Column {idx + 1}",
                "sample_value": col_vals[0] if col_vals else "",
                "kind": kind,
                "starts_at": starts_at,
            }
        )

    def _resolve_col_choice(choice: Union[int, str, None], allow_none: bool) -> Optional[int]:
        if choice is None:
            return None if allow_none else 0
        if isinstance(choice, int):
            return choice if 0 <= choice < ncols else None
        s = str(choice).strip()
        if s.lower() == "none" or s == "":
            return None if allow_none else None
        if s.lower() == "auto":
            return None
        if s.isdigit():
            val = int(s)
            return val if 0 <= val < ncols else None
        for cm in columns_meta:
            if cm["header"] and cm["header"].lower() == s.lower():
                return int(cm["index_0"])
        return None

    # Auto-pick or resolve frame_col (0-based index or None)
    fc_is_auto = isinstance(frame_col, str) and frame_col.strip().lower() == "auto"
    fc_is_none = frame_col is None or (isinstance(frame_col, str) and frame_col.strip().lower() in ("none", ""))
    if fc_is_none:
        resolved_fc_idx: Optional[int] = None
    elif not fc_is_auto:
        resolved_fc_idx = _resolve_col_choice(frame_col, allow_none=True)
    else:
        resolved_fc_idx = None
        if ncols >= 2:
            for cm in columns_meta:
                hdr_l = (cm["header"] or "").lower()
                if hdr_l in ("frame", "frame_idx", "frame_id", "frame_index", "frame_number", "index", "idx") and cm["kind"] in ("frame_index", "numeric"):
                    resolved_fc_idx = int(cm["index_0"])
                    break
            if resolved_fc_idx is None:
                for cm in columns_meta:
                    if cm["kind"] == "frame_index":
                        resolved_fc_idx = int(cm["index_0"])
                        break

    # Auto-pick or resolve timestamp_col (0-based index)
    ts_is_auto = timestamp_col is None or (isinstance(timestamp_col, str) and timestamp_col.strip().lower() in ("auto", ""))
    resolved_ts_idx: Optional[int] = None if ts_is_auto else _resolve_col_choice(timestamp_col, allow_none=False)
    if resolved_ts_idx is None:
        for preferred_kind in ("aol_datetime", "iso_datetime"):
            match_cm = next((cm for cm in columns_meta if cm["kind"] == preferred_kind), None)
            if match_cm is not None:
                resolved_ts_idx = int(match_cm["index_0"])
                break
    if resolved_ts_idx is None:
        for cm in columns_meta:
            if cm["index_0"] == resolved_fc_idx:
                continue
            hdr_l = (cm["header"] or "").lower()
            if any(k in hdr_l for k in ("system_time", "timestamp", "time", "trigger", "ts", "clock")):
                resolved_ts_idx = int(cm["index_0"])
                break
    if resolved_ts_idx is None:
        numeric_candidates = [
            int(cm["index_0"])
            for cm in columns_meta
            if cm["index_0"] != resolved_fc_idx and cm["kind"] in ("numeric", "frame_index")
        ]
        resolved_ts_idx = numeric_candidates[-1] if numeric_candidates else (ncols - 1)

    ts_meta = columns_meta[resolved_ts_idx]
    ts_vals = [r[resolved_ts_idx] for r in data_rows if resolved_ts_idx < len(r) and r[resolved_ts_idx] != ""]

    is_datetime = ts_meta["kind"] in ("aol_datetime", "iso_datetime")
    estimated_fps: Optional[float] = None
    if ts_meta["kind"] == "aol_datetime":
        timestamp_format = "AOL wall-clock (DD-MM-YYYY;HH:MM:SS.ffff)"
        inferred_unit = "s"
    elif ts_meta["kind"] == "iso_datetime":
        timestamp_format = "ISO-8601 wall-clock datetime"
        inferred_unit = "s"
    elif ts_meta["kind"] in ("numeric", "frame_index"):
        nums = [float(v) for v in ts_vals]
        inferred_unit, estimated_fps = _infer_numeric_time_unit(nums)
        unit_names = {"s": "seconds", "ms": "milliseconds", "us": "microseconds", "ns": "nanoseconds"}
        timestamp_format = f"Numeric timestamp ({unit_names.get(inferred_unit, inferred_unit)})"
    else:
        inferred_unit = "s"
        timestamp_format = "Unrecognized text column"

    effective_unit = (
        str(time_unit).strip().lower()
        if time_unit and str(time_unit).strip().lower() in TIME_UNIT_SCALES and not is_datetime
        else inferred_unit
    )

    eff_pattern = pattern or fpath.name
    is_aol_layout = (
        not has_header
        and ncols == 3
        and resolved_fc_idx == 0
        and resolved_ts_idx == 2
        and delim_key in ("tab", "space")
        and (ts_meta["kind"] == "aol_datetime" or effective_unit == "s")
    )
    is_standard_aol_name = (
        eff_pattern == "{camera}-relative times.txt"
        or fpath.name.lower().endswith("-relative times.txt")
    )
    if is_aol_layout and is_standard_aol_name:
        recommended_mode = "aol_tsv"
        recommended_ui_preset = "aol_tsv"
        preset_label = "AOL Rig Timestamp File ({camera}-relative times.txt)"
    elif delim_key == "comma" and (ts_meta["kind"] == "iso_datetime" or has_header):
        recommended_mode = "generic_table"
        recommended_ui_preset = "bonsai_csv"
        preset_label = "Bonsai / CSV Timestamp Table"
    else:
        recommended_mode = "generic_table"
        recommended_ui_preset = "generic_table"
        preset_label = "Custom Timestamp Table"

    # Validate actual parsing on a temporary in-memory/sample parse over sample_lines
    parse_ok = False
    parse_error: Optional[str] = None
    preview_rows: List[Dict[str, Any]] = []
    try:
        ts_series = pd.Series(ts_vals, dtype="object")
        sys_sec = _convert_timestamp_series(ts_series, TIME_UNIT_SCALES[effective_unit], fpath.name)
        sys_arr = sys_sec.to_numpy(dtype=float)
        if len(sys_arr) >= 2:
            span = float(sys_arr[-1] - sys_arr[0])
            if span > 0:
                estimated_fps = round((len(sys_arr) - 1) / span, 1)
            else:
                diffs = np.diff(sys_arr)
                pos = diffs[diffs > 0]
                if len(pos) > 0:
                    estimated_fps = round(1.0 / float(np.median(pos)), 1)
        if resolved_fc_idx is not None:
            fc_vals = [r[resolved_fc_idx] for r in data_rows if resolved_fc_idx < len(r) and r[resolved_fc_idx] != ""]
            fc_num = pd.to_numeric(pd.Series(fc_vals, dtype="object"), errors="coerce")
            if fc_num.isna().any() or (fc_num < 0).any() or (fc_num % 1 != 0).any():
                raise ValueError(f"Column {resolved_fc_idx + 1} does not contain non-negative integer frame numbers.")
            parsed_frames = fc_num.astype(int).tolist()
        else:
            parsed_frames = list(range(1, len(sys_arr) + 1))

        parse_ok = len(sys_arr) > 0
        t0 = float(sys_arr[0]) if len(sys_arr) > 0 else 0.0
        for row_i, raw_cells in enumerate(data_rows[:4]):
            rel_ms = round((float(sys_arr[row_i]) - t0) * 1000.0, 3) if row_i < len(sys_arr) else None
            preview_rows.append(
                {
                    "row_number": row_i + 1,
                    "cells": raw_cells,
                    "parsed_frame": parsed_frames[row_i] if row_i < len(parsed_frames) else row_i + 1,
                    "parsed_offset_ms": rel_ms,
                }
            )
    except Exception as exc:
        parse_ok = False
        parse_error = str(exc)
        for row_i, raw_cells in enumerate(data_rows[:4]):
            preview_rows.append(
                {
                    "row_number": row_i + 1,
                    "cells": raw_cells,
                    "parsed_frame": None,
                    "parsed_offset_ms": None,
                }
            )

    saved_delimiter = None if (recommended_mode == "aol_tsv" and override_sep is None) else (
        "\t" if delim_key == "tab" else (r"\s+" if delim_key == "space" else sep)
    )
    fc_spec_val: Union[int, str, None] = (
        None
        if resolved_fc_idx is None
        else (columns_meta[resolved_fc_idx]["header"] or resolved_fc_idx)
    )
    ts_spec_val: Union[int, str] = columns_meta[resolved_ts_idx]["header"] or resolved_ts_idx

    return {
        "file_path": str(fpath),
        "file_name": fpath.name,
        "pattern": eff_pattern,
        "has_header": has_header,
        "column_count": ncols,
        "delimiter_key": delim_key,
        "delimiter": saved_delimiter,
        "delimiter_label": _delimiter_human_label(delim_key, sep),
        "frame_col": fc_spec_val,
        "frame_col_index_0": resolved_fc_idx,
        "frame_col_1based": (resolved_fc_idx + 1) if resolved_fc_idx is not None else None,
        "timestamp_col": ts_spec_val,
        "timestamp_col_index_0": resolved_ts_idx,
        "timestamp_col_1based": resolved_ts_idx + 1,
        "timestamp_format": timestamp_format,
        "is_datetime": is_datetime,
        "time_unit": effective_unit,
        "inferred_time_unit": inferred_unit,
        "estimated_fps": estimated_fps,
        "recommended_mode": recommended_mode,
        "recommended_ui_preset": recommended_ui_preset,
        "preset_label": preset_label,
        "columns": columns_meta,
        "preview_rows": preview_rows,
        "parse_ok": parse_ok,
        "parse_error": parse_error,
    }


def _pattern_for_camera_file(filename: str, camera_name: str) -> str:
    """Build a ``{camera}`` filename pattern from *filename* and matched *camera_name*."""
    p = Path(filename)
    stem = p.stem
    pat = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(camera_name)}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    m = pat.search(stem)
    if m:
        new_stem = f"{stem[:m.start()]}{{camera}}{stem[m.end():]}"
        return f"{new_stem}{p.suffix}"
    if stem.lower() == camera_name.lower():
        return f"{{camera}}{p.suffix}"
    return filename


def inspect_sync_candidates(
    source_root: Union[Path, str],
    camera_names: Optional[Sequence[str]] = None,
    *,
    selected_pattern: Optional[str] = None,
    selected_file: Optional[str] = None,
    delimiter: Optional[str] = None,
    frame_col: Union[int, str, None] = "auto",
    timestamp_col: Union[int, str, None] = "auto",
    time_unit: Optional[str] = None,
    max_trials: int = 10,
) -> Dict[str, Any]:
    """Scan *source_root* for `.txt`, `.csv`, and `.tsv` timing candidates and auto-detect format."""
    root = Path(source_root).resolve()
    if not root.exists() or not root.is_dir():
        return {
            "root": str(root),
            "trial_count": 0,
            "cameras_detected": list(camera_names or []),
            "candidates": [],
            "selected_candidate": None,
            "detection": None,
        }

    trials = discover_flexible_trials(root, camera_names=list(camera_names) if camera_names else None)
    if not trials and camera_names:
        trials = discover_flexible_trials(root, camera_names=None)

    sample_dirs: List[Tuple[Path, str, List[str]]] = []
    for t in trials[: max(1, int(max_trials))]:
        tdir = Path(t["trial_dir"])
        rel = t["relative_path"].as_posix() if isinstance(t["relative_path"], Path) else str(t["relative_path"])
        cams_in_trial = sorted((t.get("cameras") or {}).keys())
        sample_dirs.append((tdir, rel, cams_in_trial))

    if not sample_dirs:
        # Fallback: inspect root itself if the user pointed directly to a folder of text/table files
        direct_tables = [
            c for c in sorted(root.iterdir())
            if c.is_file()
            and c.suffix.lower() in (".txt", ".csv", ".tsv")
            and c.name.lower() not in IGNORED_SYNC_FILENAMES
            and not c.name.startswith(".")
        ]
        if direct_tables:
            sample_dirs.append((root, ".", []))

    discovered_cams: List[str] = list(dict.fromkeys([
        *(str(c) for c in (camera_names or []) if c),
        *(cam for _, _, t_cams in sample_dirs for cam in t_cams),
    ]))

    grouped: Dict[str, Dict[str, Any]] = {}
    for tdir, rel_str, t_cams in sample_dirs:
        active_cams = discovered_cams or t_cams
        for child in sorted(tdir.iterdir()):
            if (
                not child.is_file()
                or child.name.startswith(".")
                or child.suffix.lower() not in (".txt", ".csv", ".tsv")
                or child.name.lower() in IGNORED_SYNC_FILENAMES
            ):
                continue
            matched_cam = match_camera_from_stem(child.stem, active_cams if active_cams else None)
            if active_cams and matched_cam not in active_cams:
                matched_cam = None
            if not active_cams and matched_cam == child.stem and not _LEGACY_CAM_TOKEN_RE.search(child.stem):
                matched_cam = None

            if matched_cam:
                cand_pattern = _pattern_for_camera_file(child.name, matched_cam)
                is_cam = True
            else:
                cand_pattern = child.name
                is_cam = False

            entry = grouped.get(cand_pattern)
            if entry is None:
                entry = {
                    "id": cand_pattern,
                    "pattern": cand_pattern,
                    "extension": child.suffix.lower(),
                    "is_camera_sidecar": is_cam,
                    "matched_cameras": set(),
                    "sample_file": str(child.resolve()),
                    "sample_file_name": child.name,
                    "sample_trial": rel_str,
                    "files_in_sample_trial": [],
                    "trials_seen": set(),
                }
                grouped[cand_pattern] = entry
            if matched_cam:
                entry["matched_cameras"].add(matched_cam)
            if rel_str == entry["sample_trial"] and child.name not in entry["files_in_sample_trial"]:
                entry["files_in_sample_trial"].append(child.name)
            entry["trials_seen"].add(rel_str)

    def _rank_candidate(item: Dict[str, Any]) -> Tuple[int, int, int, str]:
        pat_l = item["pattern"].lower()
        is_aol = 1 if pat_l == "{camera}-relative times.txt" else 0
        has_time_word = 1 if any(w in pat_l for w in ("time", "sync", "ts", "frame")) else 0
        return (
            0 if item["is_camera_sidecar"] else 1,
            -len(item["matched_cameras"]),
            -(is_aol * 2 + has_time_word),
            pat_l,
        )

    candidates: List[Dict[str, Any]] = []
    for raw_entry in sorted(grouped.values(), key=_rank_candidate):
        cams_sorted = sorted(raw_entry["matched_cameras"])
        candidates.append(
            {
                "id": raw_entry["id"],
                "pattern": raw_entry["pattern"],
                "extension": raw_entry["extension"],
                "is_camera_sidecar": raw_entry["is_camera_sidecar"],
                "matched_cameras": cams_sorted,
                "matched_camera_count": len(cams_sorted),
                "sample_file": raw_entry["sample_file"],
                "sample_file_name": raw_entry["sample_file_name"],
                "sample_trial": raw_entry["sample_trial"],
                "files_in_sample_trial": raw_entry["files_in_sample_trial"],
                "trial_coverage": len(raw_entry["trials_seen"]),
            }
        )

    chosen_cand: Optional[Dict[str, Any]] = None
    target_file_path: Optional[Path] = None
    if selected_file:
        cand_fp = Path(selected_file).expanduser().resolve()
        try:
            cand_fp.relative_to(root)
            if cand_fp.is_file():
                target_file_path = cand_fp
                chosen_cand = next(
                    (c for c in candidates if Path(c["sample_file"]).resolve() == cand_fp),
                    None,
                )
        except ValueError:
            target_file_path = None

    if chosen_cand is None and selected_pattern:
        chosen_cand = next(
            (c for c in candidates if c["pattern"].lower() == selected_pattern.strip().lower()),
            None,
        )
    if chosen_cand is None and candidates:
        chosen_cand = candidates[0]

    if target_file_path is None and chosen_cand is not None:
        target_file_path = Path(chosen_cand["sample_file"])

    detection: Optional[Dict[str, Any]] = None
    if target_file_path is not None and target_file_path.is_file():
        detection = detect_sync_file_format(
            target_file_path,
            delimiter=delimiter,
            frame_col=frame_col,
            timestamp_col=timestamp_col,
            time_unit=time_unit,
            pattern=(chosen_cand["pattern"] if chosen_cand else selected_pattern),
        )

    return {
        "root": str(root),
        "trial_count": len(trials),
        "cameras_detected": discovered_cams,
        "candidates": candidates,
        "selected_candidate": chosen_cand,
        "detection": detection,
    }


def load_camera_sync_table(
    trial_dir: Path,
    camera_name: str,
    spec: SyncSpec,
    cameras: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Locate and parse the synchronization sidecar for *camera_name* in *trial_dir*."""
    sidecar = find_sync_sidecar(trial_dir, camera_name, spec, cameras=cameras)
    if sidecar is None:
        if spec.mode in ("aol_tsv", "bonsai_tsv") and not spec.pattern:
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
            curr_dir = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in RESERVED_DIRECTORIES
                and not d.startswith(".")
                and not (
                    re.match(r"^run_\d{8}_\d{6}$", d)
                    and (curr_dir / d / "outputs" / "hardware_analysis").exists()
                )
            )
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
