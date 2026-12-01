# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "altair",
#   "lazynwb",
#   "numpy",
#   "polars",
#   "psutil",
#   "pydantic>=2.13.4",
#   "pydantic-settings>=2.14.1",
#   "neurodatabench",
# ]
# [tool.uv.sources]
# neurodatabench = { git = "https://github.com/bjhardcastle/neurodatabench" }
# ///


"""lazynwb answers for the change detection benchmark questions."""

from __future__ import annotations

import importlib.metadata
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import lazynwb
import numpy as np
import polars as pl
import pydantic_settings

import neurodatabench

logger = neurodatabench.get_logger(__name__)

_SOURCE_TYPE = "zarr"
_RUNNING_SPEED_DOWNLOAD_SAMPLES = 20_000


class Settings(pydantic_settings.BaseSettings):
    """Command-line and environment settings for the lazynwb runner."""

    model_config = pydantic_settings.SettingsConfigDict(
        cli_implicit_flags=True, cli_kebab_case=True, cli_parse_args=True, env_prefix="NDB_"
    )

    benchmark: Literal["change_detection_nwb_v0"] = "change_detection_nwb_v0"
    object_store_backend: Literal["obstore", "remfile", "s3fs"] = "obstore"
    implementation_id: str = "lazynwb"
    local_cache: Literal["cold", "warm"] = "cold"
    lazynwb_cache_path: Path | None = None
    aws_region: str = "us-west-2"

state: dict[str, Any] = {}
settings: Settings | None = None


def _settings() -> Settings:
    """Return the resolved implementation settings."""
    if settings is None:
        raise RuntimeError("Settings must be initialized before running the implementation.")
    return settings


#region Change Detection solutions
def submit_answers(context: neurodatabench.RunContext) -> None:
    """Submit answers for every benchmark question."""
    for question in context.benchmark.questions:
        logger.debug("Answering benchmark question %s.", question.id)
        match question.id:
            case "multisession_trials_hit_rate":
                answer = _multisession_trials_hit_rate(_get_trials_table(context.benchmark.data_sources[_SOURCE_TYPE]))
            case "max_running_speed":
                answer = _max_running_speed(context.benchmark.data_sources[_SOURCE_TYPE][0])
            case "multisession_mean_total_reward_volume":
                answer = _multisession_mean_total_reward_volume(context.benchmark.data_sources[_SOURCE_TYPE])
            case "change_detection_large_array":
                answer = _change_detection_large_array(context.benchmark.data_sources[_SOURCE_TYPE][0])
            case _:
                raise ValueError(f"Unsupported benchmark question: {question.id}")
        context.submit_answer(question.id, answer)


def _get_trials_table(data_sources: list[str]) -> pl.LazyFrame:
    """Return the cached multi-session units LazyFrame."""
    if "trials" not in state:
        state["trials"] = lazynwb.scan_nwb(
            data_sources,
            "/intervals/trials",
            disable_progress=True,
        )
    return state["trials"]


def _multisession_trials_hit_rate(trials: pl.LazyFrame) -> float:
    """Fraction of `intervals/trials` rows that were hits across all sessions."""
    all_hit = trials.select(pl.col("hit")).collect()
    hit_only = all_hit.filter(pl.col("hit").eq(True))
    return float(hit_only.height / all_hit.height)


def _max_running_speed(nwb_path: str) -> float:
    """Maximum running speed in the first session."""
    speed = (
        lazynwb.scan_nwb(nwb_path, "/processing/running/speed")
        .select(pl.col("data").max())
        .collect()
    )
    return float(speed["data"][0])


def _multisession_mean_total_reward_volume(nwb_paths: list[str]) -> float:
    """Average across sessions of each session's total `events/events` reward_volume."""
    events = lazynwb.scan_nwb(
        nwb_paths,
        "/events/events",
        disable_progress=True,
    )
    totals = (
        events
        .select(lazynwb.NWB_PATH_COLUMN_NAME, "reward_volume")
        .group_by(lazynwb.NWB_PATH_COLUMN_NAME)
        .agg(pl.col("reward_volume").fill_nan(None).sum().alias("total_reward_volume"))
        .collect()
    )
    return float(totals["total_reward_volume"].mean())


def _change_detection_large_array(nwb_path: str) -> float:
    """Mean of the first 20,000 samples of `processing/running/speed/data`."""
    speed = lazynwb.get_timeseries(
        nwb_path,
        "/processing/running/speed",
        exact_path=True,
    )
    data = np.asarray(
        speed.data[:_RUNNING_SPEED_DOWNLOAD_SAMPLES],
        dtype=np.float64,
    )
    return float(np.mean(data))
#endregion


#region Runtime Configuration
def _backend() -> str:
    """Return the requested lazynwb object-store backend label."""
    return _settings().object_store_backend


def _configure_backend(backend: str) -> None:
    """Configure backend switches exposed by the installed lazynwb version."""
    version = _lazynwb_version()
    logger.debug("Configuring lazynwb %s backend %s.", version, backend)
    if version.split(".", maxsplit=1)[0] == "0":
        if backend not in {"obstore", "remfile", "s3fs"}:
            raise ValueError(f"Unsupported lazynwb pre-1.0 backend: {backend}")
        lazynwb.config.use_obstore = backend == "obstore"
        lazynwb.config.use_remfile = backend == "remfile"
        lazynwb.config.fsspec_storage_options = {"anon": True}
    elif backend != "obstore":
        raise ValueError(f"lazynwb {version} uses obstore; got backend {backend!r}.")


def _lazynwb_version() -> str:
    """Return the installed lazynwb distribution version."""
    return importlib.metadata.version("lazynwb")


def _set_catalog_cache_path() -> Path:
    """Point lazynwb at a matrix-provided cache or a fresh isolated cache."""
    cache_path = _settings().lazynwb_cache_path
    if cache_path is None:
        cache_dir = Path(tempfile.mkdtemp(prefix="neurodatabench-lazynwb-"))
        cache_path = cache_dir / "catalog.sqlite"
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["LAZYNWB_CATALOG_CACHE_PATH"] = cache_path.as_posix()
    return cache_path


def _local_cache() -> neurodatabench.models.LocalCacheState:
    """Return local cache metadata declared for this run."""
    return _settings().local_cache


def clear_cache(context: neurodatabench.RunContext) -> None:
    """Remove the selected lazynwb catalog before a cold run."""
    logger.debug(
        "Clearing lazynwb caches for %d NWB paths before measured phases.",
        len(context.benchmark.data_sources[_SOURCE_TYPE]),
    )
    cache_path = _set_catalog_cache_path()
    for path in (cache_path, Path(f"{cache_path}-shm"), Path(f"{cache_path}-wal")):
        path.unlink(missing_ok=True)


def setup(context: neurodatabench.RunContext) -> None:
    """Configure lazynwb before answering benchmark questions."""
    logger.debug("Preparing lazynwb for %d NWB paths.", len(context.benchmark.data_sources[_SOURCE_TYPE]))
    _set_catalog_cache_path()
    os.environ.setdefault("AWS_REGION", _settings().aws_region)

    lazynwb.config.anon = True
    _configure_backend(_backend())
    state.clear()


def teardown(context: neurodatabench.RunContext) -> None:
    """Release process-level resources."""
    logger.debug("Clearing lazynwb state for %d NWB paths.", len(context.benchmark.data_sources[_SOURCE_TYPE]))
    state.clear()
#endregion


if __name__ == "__main__":
    settings = Settings()
    neurodatabench.main(
        implementation_id=settings.implementation_id,
        implementation_nwb_interface="lazynwb",
        implementation_object_store_backend=_backend(),
        implementation_local_cache=_local_cache(),
        implementation_remote_cache=False,
        benchmark=settings.benchmark,
        setup=setup,
        clear_cache=None if _local_cache() == "warm" else clear_cache,
        submit_answers=submit_answers,
        teardown=teardown,
    )
