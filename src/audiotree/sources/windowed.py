"""Length-aware windowed audio sampling for grain pipelines.

``create_windowed_audio_dataset`` changes the unit of sampling from the *file*
(as in :func:`audiotree.sources.create_audio_dataset`) to a *window* (a fixed
``duration`` excerpt). Every file is tiled into ``m_i`` evenly spaced slots,
where ``m_i`` scales with the file's length via a tunable power ``alpha``:

* ``alpha = 0`` -> one slot per file (uniform per file, the file-as-unit default).
* ``alpha = 1`` -> one slot per natural ``hop`` window (sampling frequency
  proportional to length; even coverage per second of audio).
* ``0 < alpha < 1`` -> in between (e.g. ``alpha = 0.5`` is ``sqrt(length)``).

The slots of all files are flattened into one index and globally shuffled by
grain, which scatters any single (possibly hour-long) file's slots uniformly
across the epoch -> diverse batches. Each slot owns a contiguous ``stride`` of
the file's valid-offset range, and ``jitter`` draws a random offset within that
stride, so coverage spans the whole file at every ``alpha`` while never
repeating an exact excerpt across epochs.

Because each slot's offset is confined to ``[0, duration_of_file - duration]``,
windows never run past end-of-file -- clamping is built into the tiling.
"""

import functools
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Mapping, Optional
from uuid import uuid4

import grain
import librosa
import numpy as np
import soundfile

from audiotree import AudioTree, _format
from audiotree._bagz import require_bagz
from audiotree._fs import safe_join, write_json_atomic
from audiotree.loudness import _window_samples

from .core import (
    _default_extensions,
    _derive_seed_pair,
    _validate_num_epochs,
    find_audio_files,
)

_LUFS_MANIFEST = "manifest.json"
_DEFAULT_LUFS_CUTOFF = -40.0

# Keys ``load_window_lufs`` reads without a fallback. Missing any of them is a
# corrupt (truncated, hand-edited) cache manifest, and checking them up front
# turns a later raw ``KeyError`` into a named "Invalid manifest" error --
# before the bagz file is even opened. ``sample_rate`` and ``mono`` are
# deliberately absent: they are read with defaults.
_LUFS_REQUIRED_KEYS = ("lufs_window_sec", "filepaths", "durations", "bagz_file")


@dataclass(frozen=True)
class WindowConfig:
    """Windowing knobs for length-aware sampling, bundled for reuse.

    Pass an instance as ``window=`` to
    :func:`~audiotree.sources.create_balanced_audio_dataset` to build every
    file-based group with :func:`create_windowed_audio_dataset` instead of the
    default one-excerpt-per-file behavior. The fields mirror that function's
    windowing arguments (``sample_rate``/``mono`` stay on the dataset call so a
    single value applies across groups).

    Attributes:
        duration: Length in seconds of each excerpt.
        hop: Stride in seconds between natural windows at ``alpha == 1``; defaults
            to ``duration`` (non-overlapping) when None.
        alpha: Length power for slots-per-file (0 = uniform per file, 1 =
            proportional to length).
        jitter: Randomize each draw's offset within its slot's stride.
        lufs_cache: Optional path to a cache from
            :func:`build_window_lufs_cache` for build-time saliency filtering.
        lufs_cutoff: Minimum per-window LUFS to keep a slot, -40 if None.
            Requires ``lufs_cache``.
        lufs_window_sec: Analysis window of the loudness cache. Leave it None to
            use the window stored in ``lufs_cache``; a different value raises.
    """

    duration: float = 1.0
    hop: Optional[float] = None
    alpha: float = 1.0
    jitter: bool = True
    lufs_cache: Optional[str] = None
    lufs_cutoff: Optional[float] = None
    lufs_window_sec: Optional[float] = None


def scan_durations(filepaths: List[str]) -> dict[str, float]:
    """Read each file's duration in seconds from its header (no decode).

    ``soundfile.info`` reads only the container header, so this is cheap enough
    to run over tens of thousands of files. Persist the result (e.g. JSON/NPZ)
    and pass it back as ``durations=`` to skip the scan on subsequent runs; the
    slot index is a pure function of these durations, so ``alpha``/``hop``/
    ``duration`` can be retuned without re-reading any headers.

    Args:
        filepaths: Audio file paths to inspect.

    Returns:
        A mapping from filepath to duration in seconds.
    """
    return {fp: soundfile.info(fp).duration for fp in filepaths}


def _file_windows(
    fp: str,
    lufs_window_sec: float,
    sample_rate: int | None,
    mono: bool,
) -> tuple[np.ndarray, int]:
    """Read ``fp`` and tile it into non-overlapping windows.

    Returns ``(windows, sr)`` where ``windows`` has shape
    ``(num_windows, channels, window_samples)`` (empty along axis 0 if the file
    is shorter than one window) and ``sr`` is the (possibly resampled) rate. The
    trailing partial window is dropped, matching per-window LUFS conventions.
    """
    audio, sr = soundfile.read(fp, dtype="float32", always_2d=True)  # (samples, ch)
    audio = audio.T  # (channels, samples)
    if mono and audio.shape[0] > 1:
        audio = audio.mean(axis=0, keepdims=True)
    if sample_rate is not None and sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        sr = sample_rate

    # Round rather than truncate (via the shared helper), so the analysis grid
    # here agrees with ``replace_lufs`` and with the seconds-based cell mapping
    # in ``_build_slot_index``: ``int(0.7 * 44100)`` is 30869, one sample short
    # of the true window, drifting the grid one sample per window.
    window_samples = _window_samples(lufs_window_sec, sr)
    channels = audio.shape[0]
    num_windows = audio.shape[1] // window_samples if window_samples > 0 else 0
    if num_windows == 0:
        return np.zeros((0, channels, max(window_samples, 1)), dtype=np.float32), sr

    audio = audio[:, : num_windows * window_samples]
    # (channels, num_windows * ws) -> (num_windows, channels, ws)
    windows = audio.reshape(channels, num_windows, window_samples).transpose(1, 0, 2)
    return np.ascontiguousarray(windows, dtype=np.float32), sr


def precompute_window_lufs(
    filepaths: List[str],
    lufs_window_sec: float,
    *,
    sample_rate: int | None = 44_100,
    mono: bool = True,
) -> dict[str, np.ndarray]:
    """Compute a per-file windowed-LUFS array for build-time saliency filtering.

    Each value is the integrated loudness (LUFS, ITU-R BS.1770) of one
    non-overlapping ``lufs_window_sec`` window, measured on the **CPU** with
    the upstream ``loudness`` library (``loudness.integrated_loudness``, the same
    kernel :meth:`AudioTree.replace_lufs` uses for NumPy waveforms). This is a
    one-time offline pass that runs entirely on the CPU -- it performs no
    JAX/GPU computation -- so it is safe to run before forking grain workers and
    keeps the data-source layer free of GPU work. Files are processed serially in
    a single pass; there is no cross-file parallelism.

    The arrays are **ragged** (length scales with file duration); files shorter
    than one window get an empty array, which downstream filtering treats as
    "keep". The result is suitable for passing as ``lufs_per_file=`` to
    :func:`create_windowed_audio_dataset`; use :func:`build_window_lufs_cache`
    to compute and persist it to disk (bagz) in one pass.

    The ``sample_rate`` and ``mono`` defaults match those of
    :func:`create_windowed_audio_dataset`, so by default the loudness reflects
    exactly the audio the model trains on; pass matching values if you change the
    dataset's. Files are normalized per these (resample to ``sample_rate``,
    average to mono); ``sample_rate=None`` keeps each file's native rate. Windows
    are measured independently, so files need not share a shape.

    TODO: very long files are read fully into RAM before windowing; segment-read
    them if hour-plus files strain memory.

    Args:
        filepaths: Audio file paths to analyze.
        lufs_window_sec: Analysis window length in seconds (independent of
            the training ``duration``). Should be at least 0.4s for a valid LUFS
            measurement.
        sample_rate: Resample every file to this rate before analysis, or None to
            keep each file's native rate. Defaults to the dataset's ``sample_rate``.
        mono: If True (the dataset default), average channels to mono first.

    Returns:
        A mapping from filepath to a 1-D ``float32`` array of per-window LUFS.
    """
    import loudness

    out: dict[str, np.ndarray] = {}
    for fp in filepaths:
        windows, sr = _file_windows(fp, lufs_window_sec, sample_rate, mono)
        if windows.shape[0] == 0:
            # Too short for even one analysis window; no saliency info.
            out[fp] = np.zeros((0,), dtype=np.float32)
            continue
        # ``integrated_loudness`` expects time-major ``(samples, channels)``.
        out[fp] = np.array(
            [
                loudness.integrated_loudness(np.ascontiguousarray(window.T), sr)
                for window in windows
            ],
            dtype=np.float32,
        )
    return out


@dataclass(frozen=True)
class WindowLufsCache:
    """A loaded windowed-loudness cache (see :func:`load_window_lufs`).

    Attributes:
        lufs: Mapping from filepath to its 1-D per-window LUFS array.
        durations: Mapping from filepath to duration in seconds, or ``None`` if
            durations were not stored.
        lufs_window_sec: The analysis window length the cache was built with.
        sample_rate: The sample rate the loudness was measured at (``None`` if
            native rates were used).
        mono: Whether channels were averaged to mono before measuring.
        file_sizes: Mapping from filepath to its byte size when the cache was
            built, or ``None`` for caches written before sizes were recorded.
            Used to detect a file re-rendered in place, whose cached durations
            and loudness would otherwise silently describe audio that no
            longer exists. (A rewrite that keeps the byte size identical is
            not detectable this way.)
    """

    lufs: dict[str, np.ndarray]
    durations: Optional[dict[str, float]]
    lufs_window_sec: float
    sample_rate: Optional[int]
    mono: bool
    file_sizes: Optional[dict[str, int]] = None


def save_window_lufs(
    out_dir: str | Path,
    lufs_per_file: Mapping[str, np.ndarray],
    *,
    lufs_window_sec: float,
    durations: Optional[Mapping[str, float]] = None,
    sample_rate: Optional[int] = None,
    mono: bool = True,
) -> Path:
    """Persist a windowed-loudness cache to ``out_dir`` as bagz + JSON manifest.

    The ragged per-file LUFS arrays are stored as one ``float32`` record each in
    a single Bagz file (no padding), in the order of
    ``lufs_per_file``. A ``manifest.json`` records the filepaths (parallel to
    the bagz records), the analysis window, optional durations, the
    ``sample_rate``/``mono`` the loudness was measured at (so the dataset can
    verify the cache matches the audio it loads), and each file's byte size,
    so a file re-rendered in place after the build is refused at dataset
    construction rather than silently keeping stale durations and loudness.
    A rewrite that keeps the byte size identical is not detectable this way
    (see :class:`WindowLufsCache`).

    Replacing a cache publishes a new manifest and keeps its previous Bagz
    file available for readers that have already opened the previous manifest.

    Args:
        out_dir: Directory to write the cache into (created if missing).
        lufs_per_file: Mapping from filepath to its per-window LUFS array.
        lufs_window_sec: Analysis window length the arrays were computed with.
        durations: Optional mapping from filepath to duration in seconds; stored
            so the cache can also supply ``durations=`` to the dataset.
        sample_rate: The sample rate the loudness was measured at (``None`` if
            native). Stored for the dataset's consistency check.
        mono: Whether channels were averaged to mono before measuring.

    Returns:
        The cache directory as a ``Path``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filepaths = list(lufs_per_file.keys())

    # Record each file's byte size so a file re-rendered in place after the
    # cache was built names itself at load time instead of silently keeping
    # the old durations and loudness. A file that vanished between analysis
    # and here gets no size; the dataset's slot builder reports it anyway.
    file_sizes = []
    for fp in filepaths:
        try:
            file_sizes.append(os.path.getsize(fp))
        except OSError:
            file_sizes.append(None)

    bagz_path = out_dir / f"lufs-{uuid4().hex}.bagz"
    manifest = {
        **_format.header(_format.LUFS_WINDOWS_CACHE),
        "lufs_window_sec": float(lufs_window_sec),
        "sample_rate": int(sample_rate) if sample_rate is not None else None,
        "mono": bool(mono),
        "filepaths": filepaths,
        "durations": (
            [float(durations[fp]) for fp in filepaths]
            if durations is not None
            else None
        ),
        "file_sizes": file_sizes,
        "bagz_file": bagz_path.name,
    }
    # Only the manifest is published in place. Its payload has a unique name
    # so overlapping writes and readers of an earlier manifest remain safe.
    bagz = require_bagz("writing windowed-LUFS caches")
    try:
        writer = bagz.Writer(str(bagz_path))
        try:
            for fp in filepaths:
                writer.write(np.asarray(lufs_per_file[fp], dtype=np.float32).tobytes())
        finally:
            writer.close()
        write_json_atomic(out_dir / _LUFS_MANIFEST, manifest, indent=None)
    except Exception:
        bagz_path.unlink(missing_ok=True)
        raise
    return out_dir


def load_window_lufs(cache_dir: str | Path) -> WindowLufsCache:
    """Load a windowed-loudness cache written by :func:`save_window_lufs`.

    Args:
        cache_dir: Directory containing ``manifest.json`` and its Bagz file.

    Returns:
        A :class:`WindowLufsCache` with the per-file LUFS arrays, optional
        durations, and the analysis window length.

    Raises:
        ValueError: If the manifest is missing required keys or malformed --
            checked before the bagz file is opened, so a truncated or
            hand-edited manifest names itself instead of dying on a raw
            ``KeyError``.
    """
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / _LUFS_MANIFEST
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    _format.check(manifest, _format.LUFS_WINDOWS_CACHE, source=str(manifest_path))

    for key in _LUFS_REQUIRED_KEYS:
        if key not in manifest:
            raise ValueError(
                f"Invalid manifest {manifest_path}: missing required top-level "
                f"key {key!r}"
            )
    filepaths = manifest["filepaths"]
    if not isinstance(filepaths, list):
        raise ValueError(
            f"Invalid manifest {manifest_path}: 'filepaths' must be a list, "
            f"got {type(filepaths).__name__}"
        )
    if not isinstance(manifest["bagz_file"], str):
        raise ValueError(
            f"Invalid manifest {manifest_path}: 'bagz_file' must be a string, "
            f"got {manifest['bagz_file']!r}"
        )

    reader = require_bagz("reading windowed-LUFS caches").Reader(
        str(safe_join(cache_dir, manifest["bagz_file"], description="cache file"))
    )
    if len(reader) != len(filepaths):
        raise RuntimeError(
            f"Cache corruption: {len(reader)} bagz records for "
            f"{len(filepaths)} filepaths in {cache_dir}."
        )
    lufs_per_file = {
        fp: np.frombuffer(reader[i], dtype=np.float32).copy()
        for i, fp in enumerate(filepaths)
    }

    def _parallel_list(key: str) -> Optional[list]:
        """A manifest list parallel to ``filepaths``, length-checked.

        ``zip`` truncates silently, so a hand-edited or corrupted manifest
        whose list is shorter than ``filepaths`` would quietly drop the tail
        files' values -- exactly the corruption class the checks above exist
        to name.
        """
        values = manifest.get(key)
        if values is None:
            return None
        if not isinstance(values, list) or len(values) != len(filepaths):
            count = len(values) if isinstance(values, list) else values
            raise ValueError(
                f"Invalid manifest {manifest_path}: {key!r} has {count!r} "
                f"entries for {len(filepaths)} filepaths."
            )
        return values

    durations = _parallel_list("durations")
    if durations is not None:
        durations = dict(zip(filepaths, durations))

    # Caches written before sizes were recorded have no "file_sizes" key.
    file_sizes = _parallel_list("file_sizes")
    if file_sizes is not None:
        file_sizes = {
            fp: size for fp, size in zip(filepaths, file_sizes) if size is not None
        }

    return WindowLufsCache(
        lufs=lufs_per_file,
        durations=durations,
        lufs_window_sec=manifest["lufs_window_sec"],
        sample_rate=manifest.get("sample_rate"),
        mono=manifest.get("mono", True),
        file_sizes=file_sizes,
    )


def build_window_lufs_cache(
    filepaths: List[str],
    lufs_window_sec: float,
    out_dir: str | Path,
    *,
    sample_rate: int | None = 44_100,
    mono: bool = True,
    durations: Optional[Mapping[str, float]] = None,
) -> Path:
    """Compute and persist a windowed-loudness cache in one preprocessing pass.

    Convenience wrapper that runs :func:`precompute_window_lufs`, scans
    durations (via :func:`scan_durations` unless ``durations`` is given), and
    writes both to ``out_dir`` with :func:`save_window_lufs`. Run this once
    offline, then pass ``lufs_cache=out_dir`` to
    :func:`create_windowed_audio_dataset`.

    Args:
        filepaths: Audio file paths to analyze.
        lufs_window_sec: Analysis window length in seconds.
        out_dir: Directory to write the cache into.
        sample_rate: If given, resample every file to this rate before analysis.
        mono: If True, average channels to mono before analysis.
        durations: Optional precomputed durations; scanned from headers if None.

    Returns:
        The cache directory as a ``Path``.
    """
    lufs_per_file = precompute_window_lufs(
        filepaths,
        lufs_window_sec,
        sample_rate=sample_rate,
        mono=mono,
    )
    if durations is None:
        durations = scan_durations(filepaths)
    return save_window_lufs(
        out_dir,
        lufs_per_file,
        lufs_window_sec=lufs_window_sec,
        durations=durations,
        sample_rate=sample_rate,
        mono=mono,
    )


def _build_slot_index(
    filepaths: List[str],
    durations: Mapping[str, float],
    duration: float,
    hop: float,
    alpha: float,
    lufs_per_file: Optional[Mapping[str, np.ndarray]],
    lufs_window_sec: float,
    lufs_cutoff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the flat, globally-shuffleable slot index.

    Returns four parallel arrays (one entry per slot): the file index, the
    nominal offset (seconds), the per-slot ``stride`` (the jitter span), and the
    maximum legal offset for that file (``duration_of_file - duration``, clamped
    at 0). See the module docstring for the tiling math.
    """
    file_idx_parts: List[np.ndarray] = []
    offset_parts: List[np.ndarray] = []
    stride_parts: List[np.ndarray] = []
    max_offset_parts: List[np.ndarray] = []

    for i, fp in enumerate(filepaths):
        if fp not in durations:
            raise ValueError(
                f"No duration recorded for {fp!r}: the durations mapping (from "
                f"a lufs_cache or an explicit durations= argument) predates "
                f"this file. Rebuild the cache with build_window_lufs_cache "
                f"over the current file list, or pass durations=None to "
                f"rescan the file headers."
            )
        file_duration = durations[fp]
        # Valid offsets keep the whole excerpt inside the file. A file shorter
        # than ``duration`` collapses to a single slot at offset 0 (padded by
        # ``from_file``'s ``pad_mode``).
        usable = max(0.0, file_duration - duration)
        natural_windows = max(1, int(math.floor(usable / hop)) + 1)
        num_slots = max(1, int(round(natural_windows**alpha)))
        stride = usable / num_slots  # slots tile [0, usable] with no gaps

        j = np.arange(num_slots)
        offsets = (j * stride).astype(np.float32)

        keep = np.ones(num_slots, dtype=bool)
        if lufs_per_file is not None:
            if fp not in lufs_per_file:
                # Fail loud, and say what happened: a bare KeyError names only
                # the path, not the stale cache or the remedy.
                raise ValueError(
                    f"No windowed-LUFS entry for {fp!r}: the loudness cache "
                    f"predates this file. Rebuild it with "
                    f"build_window_lufs_cache over the current file list."
                )
            lufs = lufs_per_file[fp]
            if lufs.size > 0:
                # Map each slot's center to its loudness-grid cell.
                centers = offsets + duration / 2.0
                cell = np.clip(
                    (centers / lufs_window_sec).astype(int), 0, lufs.size - 1
                )
                keep = lufs[cell] >= lufs_cutoff

        if not keep.any():
            continue

        file_idx_parts.append(np.full(int(keep.sum()), i, dtype=np.int32))
        offset_parts.append(offsets[keep])
        stride_parts.append(np.full(int(keep.sum()), stride, dtype=np.float32))
        max_offset_parts.append(np.full(int(keep.sum()), usable, dtype=np.float32))

    if not file_idx_parts:
        raise RuntimeError(
            "No slots were produced. If loudness filtering is enabled, the "
            f"cutoff ({lufs_cutoff} LUFS) may have rejected every window."
        )

    return (
        np.concatenate(file_idx_parts),
        np.concatenate(offset_parts),
        np.concatenate(stride_parts),
        np.concatenate(max_offset_parts),
    )


def _load_slot(
    slot_id: int,
    rng: np.random.Generator,
    *,
    filepaths: List[str],
    file_idx: np.ndarray,
    offset: np.ndarray,
    stride: np.ndarray,
    max_offset: np.ndarray,
    jitter: bool,
    sample_rate: int,
    duration: float,
    mono: bool,
    pad_mode: Literal["constant", "edge", "reflect", "symmetric", "wrap"] | None,
    source: str | None,
) -> AudioTree:
    """Load the excerpt for one slot, jittering the offset within its stride."""
    i = int(file_idx[slot_id])
    off = float(offset[slot_id])
    if jitter:
        off += float(rng.uniform(0.0, float(stride[slot_id])))
    # Clamp keeps the excerpt inside the file even with float round-off.
    off = min(off, float(max_offset[slot_id]))
    return AudioTree.from_file(
        filepaths[i],
        sample_rate=sample_rate,
        offset=off,
        duration=duration,
        mono=mono,
        pad_mode=pad_mode,
        source=source,
    )


def create_windowed_audio_dataset(
    sources: List[str] | str | None = None,
    filepaths: List[str] | None = None,
    *,
    duration: float = 1.0,
    hop: float | None = None,
    alpha: float = 1.0,
    jitter: bool = True,
    durations: Optional[Mapping[str, float]] = None,
    lufs_cache: str | Path | None = None,
    lufs_per_file: Optional[Mapping[str, np.ndarray]] = None,
    lufs_window_sec: float | None = None,
    lufs_cutoff: float | None = None,
    shuffle: bool = True,
    num_epochs: int | None = 1,
    shuffle_seed: int = 0,
    excerpt_seed: int | None = None,
    sample_rate: int = 44_100,
    mono: bool = True,
    pad_mode: (
        Literal["constant", "edge", "reflect", "symmetric", "wrap"] | None
    ) = "constant",
    extensions: Optional[List[str]] = None,
    source: str | None = None,
) -> grain.MapDataset:
    """Create a length-aware, evenly-covering MapDataset of audio windows.

    Unlike :func:`create_audio_dataset` (one random excerpt per file per epoch),
    this tiles every file into ``m_i`` slots with ``m_i`` proportional to
    ``length ** alpha``, flattens all slots into one globally shuffled index, and
    draws a jittered excerpt from each. The result samples long files more often
    than short ones (tunable via ``alpha``), covers each file evenly, and keeps
    batches diverse because grain scatters any one file's slots across the epoch.

    Args:
        sources: A directory path, file path, or glob pattern (e.g.
            ``"/data/*/mixture.wav"``), or a list of them. See
            :func:`find_audio_files` for how each entry is resolved. Mutually
            exclusive with ``filepaths`` -- provide exactly one.
        filepaths: An explicit list of audio file paths. Mutually exclusive with
            ``sources``.
        duration: Length in seconds of each excerpt.
        hop: Stride in seconds between natural windows at ``alpha == 1``. Defaults
            to ``duration`` (non-overlapping).
        alpha: Length power for slots-per-file (``0`` = uniform per file, ``1`` =
            proportional to length). See the module docstring.
        jitter: If True, randomize each draw's offset within its slot's stride so
            coverage spans the whole file and excerpts never repeat across epochs.
        durations: Optional precomputed ``{filepath: seconds}`` cache (see
            :func:`scan_durations`). If None, durations are scanned from headers
            (or taken from ``lufs_cache`` if it stored them).
        lufs_cache: Optional path to an on-disk cache written by
            :func:`build_window_lufs_cache`. When given, its per-file LUFS
            arrays, analysis window, and durations are loaded and used for
            build-time saliency filtering (overridable by the explicit
            ``lufs_per_file`` / ``durations`` args).
        lufs_per_file: Optional precomputed per-file windowed-LUFS arrays (see
            :func:`precompute_window_lufs`). If given, slots whose center is
            below ``lufs_cutoff`` are dropped at build time. If None and no
            ``lufs_cache`` (the default), no loudness filtering is done --
            assume curated data.
        lufs_window_sec: Analysis window of ``lufs_per_file`` in seconds.
            Required when ``lufs_per_file`` is given without a ``lufs_cache``.
            It describes arrays that were already measured, so it cannot change
            the window of a ``lufs_cache``. A value that differs from the
            cache's window raises unless ``lufs_per_file`` replaces its arrays.
        lufs_cutoff: Minimum per-window LUFS to keep a slot, -40 if None.
            Raises if set without ``lufs_cache`` or ``lufs_per_file``, because
            there is no loudness to compare it with.
        shuffle: Whether to globally shuffle slots (required for batch diversity).
        num_epochs: How many passes over the slot index the dataset yields.
            ``None`` repeats forever (training); an integer ``n >= 1`` yields
            exactly ``n`` passes; ``0`` or a negative count raises. Defaults to
            a single finite pass, which covers every slot exactly once.
        shuffle_seed: Seed for the global slot shuffle. Derived, not used
            verbatim; see ``excerpt_seed``.
        excerpt_seed: Seed for jitter. Defaults to ``shuffle_seed``. The shuffle
            and jitter streams come from two different draws of one
            :class:`numpy.random.SeedSequence`, so slot order and jitter offsets
            stay independent even when a single seed feeds both.
        sample_rate: Target sample rate for loaded audio.
        mono: Whether to convert audio to mono.
        pad_mode: Padding mode for files shorter than ``duration`` (numpy.pad
            modes), or None to not pad.
        extensions: Audio extensions to search when using ``sources``.
        source: Optional source group name stored as provenance.

    Returns:
        A grain.MapDataset over audio windows.
    """
    # Validate duration before hop defaults from it, so a duration=0 mistake is
    # reported as a duration error rather than being blamed on hop below.
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}.")
    if hop is None:
        hop = duration
    num_epochs = _validate_num_epochs(num_epochs)
    shuffle_stream_seed, derived_excerpt_seed = _derive_seed_pair(shuffle_seed)
    excerpt_stream_seed = (
        derived_excerpt_seed
        if excerpt_seed is None
        else _derive_seed_pair(excerpt_seed)[1]
    )
    if hop <= 0:
        raise ValueError(f"hop must be positive, got {hop}.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

    if (sources is None) == (filepaths is None):
        raise ValueError(
            "Provide exactly one of `sources` or `filepaths` "
            f"(got sources={sources!r}, filepaths={filepaths!r})."
        )

    if filepaths is None:
        if extensions is None:
            extensions = _default_extensions
        filepaths = find_audio_files(sources, extensions)
        if not filepaths:
            raise RuntimeError(
                f"No audio files found in sources {sources} with extensions {extensions}"
            )
    else:
        filepaths = [str(fp) for fp in filepaths]
        if not filepaths:
            raise ValueError("`filepaths` must be a non-empty list of file paths.")

    # Resolve the optional on-disk loudness cache; explicit args take precedence.
    if lufs_cache is not None:
        cache = load_window_lufs(lufs_cache)
        # The cached loudness only reflects the audio the dataset loads if it was
        # measured at the same sample_rate/mono; otherwise the cutoff is applied
        # to a different signal than the model sees.
        if cache.sample_rate is not None and cache.sample_rate != sample_rate:
            raise ValueError(
                f"lufs_cache was measured at sample_rate={cache.sample_rate} "
                f"but the dataset loads at sample_rate={sample_rate}. Rebuild the "
                "cache with a matching sample_rate."
            )
        if cache.mono != mono:
            raise ValueError(
                f"lufs_cache was measured with mono={cache.mono} but the "
                f"dataset loads with mono={mono}. Rebuild the cache with a "
                "matching mono setting."
            )
        # A file re-rendered in place after the cache was built would silently
        # keep the cached durations and loudness -- slots and offsets computed
        # for audio that no longer exists. Byte sizes were recorded at build
        # time, so a changed file names itself here. (Missing files, and files
        # added after the build, are reported by the slot builder below.)
        if cache.file_sizes is not None:
            stale = []
            for fp in filepaths:
                expected_size = cache.file_sizes.get(fp)
                if expected_size is None:
                    continue
                try:
                    if os.path.getsize(fp) != expected_size:
                        stale.append(fp)
                except OSError:
                    continue
            if stale:
                shown = ", ".join(repr(fp) for fp in stale[:3])
                more = f" (and {len(stale) - 3} more)" if len(stale) > 3 else ""
                raise ValueError(
                    f"lufs_cache is stale: {shown}{more} changed on disk since "
                    f"the cache was built. Rebuild it with "
                    f"build_window_lufs_cache."
                )
        if lufs_per_file is None:
            lufs_per_file = cache.lufs
            # The window converts a time to an index into the cached arrays, so
            # a different value would read the loudness of the wrong audio.
            if lufs_window_sec is not None and not math.isclose(
                lufs_window_sec, cache.lufs_window_sec, rel_tol=1e-6
            ):
                raise ValueError(
                    f"lufs_cache was measured with "
                    f"lufs_window_sec={cache.lufs_window_sec} but "
                    f"lufs_window_sec={lufs_window_sec} was requested. Omit "
                    f"lufs_window_sec to use the cache's window, or rebuild the "
                    f"cache with the one you want."
                )
        if lufs_window_sec is None:
            lufs_window_sec = cache.lufs_window_sec
        if durations is None:
            durations = cache.durations

    if lufs_per_file is None and lufs_cutoff is not None:
        raise ValueError(
            f"lufs_cutoff={lufs_cutoff} has no loudness data to filter on. Pass "
            f"a lufs_cache from build_window_lufs_cache (or lufs_per_file), or "
            f"omit lufs_cutoff to keep every slot."
        )

    if lufs_per_file is not None:
        if lufs_window_sec is None:
            raise ValueError(
                "lufs_window_sec is required when lufs_per_file is provided "
                "without a lufs_cache."
            )
        if lufs_window_sec <= 0:
            raise ValueError(
                f"lufs_window_sec must be positive, got {lufs_window_sec}."
            )

    if durations is None:
        durations = scan_durations(filepaths)

    file_idx, offset, stride, max_offset = _build_slot_index(
        filepaths=filepaths,
        durations=durations,
        duration=duration,
        hop=hop,
        alpha=alpha,
        lufs_per_file=lufs_per_file,
        # Unused when lufs_per_file is None; a placeholder keeps arithmetic valid.
        # Validated positive above whenever filtering is actually active.
        lufs_window_sec=1.0 if lufs_window_sec is None else lufs_window_sec,
        lufs_cutoff=_DEFAULT_LUFS_CUTOFF if lufs_cutoff is None else lufs_cutoff,
    )

    # Source over slot ids; lookups go through the parallel arrays above.
    ds = grain.MapDataset.source(range(len(file_idx)))

    if shuffle:
        ds = ds.seed(shuffle_stream_seed).shuffle()
    ds = ds.repeat() if num_epochs is None else ds.repeat(num_epochs)

    load_fn = functools.partial(
        _load_slot,
        filepaths=filepaths,
        file_idx=file_idx,
        offset=offset,
        stride=stride,
        max_offset=max_offset,
        jitter=jitter,
        sample_rate=sample_rate,
        duration=duration,
        mono=mono,
        pad_mode=pad_mode,
        source=source,
    )
    ds = ds.seed(excerpt_stream_seed).random_map(load_fn)

    return ds
