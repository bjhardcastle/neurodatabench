# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "altair",
#   "hdmf-zarr",
#   "numpy",
#   "pandas",
#   "psutil",
#   "pydantic>=2.13.4",
#   "pydantic-settings>=2.14.1",
#   "pynwb",
#   "s3fs",
#   "zarr<3",
#   "neurodatabench",
# ]
# [tool.uv.sources]
# neurodatabench = { git = "https://github.com/bjhardcastle/neurodatabench" }
# ///


"""PyNWB NWBZarrIO answers for the change detection benchmark questions."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pydantic_settings
from hdmf_zarr import NWBZarrIO

import neurodatabench

logger = neurodatabench.get_logger(__name__)

_SOURCE_TYPE = "zarr"
_RUNNING_SPEED_DOWNLOAD_SAMPLES = 20_000


class Settings(pydantic_settings.BaseSettings):
    """Command-line and environment settings for the PyNWB Zarr runner."""

    model_config = pydantic_settings.SettingsConfigDict(
        cli_implicit_flags=True, cli_kebab_case=True, cli_parse_args=True, env_prefix="NDB_"
    )

    benchmark: Literal["change_detection_nwb_v0"] = "change_detection_nwb_v0"
    object_store_backend: Literal["s3fs", "obstore"] = "s3fs"
    implementation_id: str = "pynwb"


settings: Settings | None = None


def _settings() -> Settings:
    """Return the resolved implementation settings."""
    if settings is None:
        raise RuntimeError("Settings must be initialized before running the implementation.")
    return settings


state: dict[str, Any] = {}


#region Change Detection solutions
def submit_answers(context: neurodatabench.RunContext) -> None:
    """Submit answers for every benchmark question."""
    files = state["files"]
    for question in context.benchmark.questions:
        logger.debug("Answering benchmark question %s.", question.id)
        match question.id:
            case "multisession_trials_hit_rate":
                answer = _multisession_trials_hit_rate(files)
            case "max_running_speed":
                answer = _max_running_speed(files[0])
            case "multisession_mean_total_reward_volume":
                answer = _multisession_mean_total_reward_volume(files)
            case "change_detection_large_array":
                answer = _change_detection_large_array(files[0])
            case _:
                raise ValueError(f"Unsupported benchmark question: {question.id}")
        context.submit_answer(question.id, answer)


def _multisession_trials_hit_rate(file_records: list[dict[str, Any]]) -> float:
    """Fraction of `intervals/trials` rows that were hits across all sessions."""
    total_trials = 0
    total_hits = 0
    for file_record in file_records:
        nwb_file = file_record["nwb_file"]
        trials = nwb_file.trials.to_dataframe()
        hit = np.asarray(trials["hit"], dtype=np.bool_)
        total_hits += int(np.count_nonzero(hit))
        total_trials += int(hit.size)
    return float(total_hits / total_trials)


def _max_running_speed(first_file_record: dict[str, Any]) -> float:
    """Maximum running speed in the first session."""
    nwb_file = first_file_record["nwb_file"]
    speed_data = np.asarray(
        nwb_file.processing["running"]["speed"].data[:], dtype=np.float64
    )
    return float(np.nanmax(speed_data))


def _multisession_mean_total_reward_volume(file_records: list[dict[str, Any]]) -> float:
    """Average across sessions of each session's total `events/events` reward_volume."""
    session_totals: list[float] = []
    for file_record in file_records:
        nwb_file = file_record["nwb_file"]
        events = nwb_file.events["events"].to_dataframe()
        reward_volume = np.asarray(events["reward_volume"], dtype=np.float64)
        session_totals.append(float(np.nansum(reward_volume)))
        logger.debug("Session total reward_volume: %s", session_totals[-1])
    return float(np.mean(session_totals))


def _change_detection_large_array(first_file_record: dict[str, Any]) -> float:
    """Mean of the first 20,000 samples of `processing/running/speed/data`."""
    nwb_file = first_file_record["nwb_file"]
    speed_series = nwb_file.processing["running"]["speed"]
    data = np.asarray(
        speed_series.data[:_RUNNING_SPEED_DOWNLOAD_SAMPLES],
        dtype=np.float64,
    )
    return float(np.mean(data, dtype=np.float64))
#endregion


#region Runtime Configuration
def _backend() -> str:
    """Return the requested NWBZarrIO object-store backend."""
    return _settings().object_store_backend


def _open_files(data_sources: list[str]) -> None:
    """Materialize each remote Zarr store as a PyNWB NWBFile in `state`."""
    state.clear()
    state["files"] = []
    try:
        for nwb_path in data_sources:
            logger.debug("Opening %s through NWBZarrIO.", nwb_path)
            nwb_io = NWBZarrIO(
                path=nwb_path,
                mode="r",
                load_namespaces=True,
                storage_options={"anon": True},
            )
            file_record: dict[str, Any] = {"nwb_io": nwb_io}
            state["files"].append(file_record)
            file_record["nwb_file"] = nwb_io.read()
    except Exception:
        logger.debug("Closing partially opened NWBZarrIO handles after setup failure.")
        _close_files()
        raise


def _close_files() -> None:
    """Close every NWBZarrIO handle and clear implementation state."""
    for file_record in reversed(state.get("files", [])):
        file_record["nwb_io"].close()
    state.clear()


def setup(context: neurodatabench.RunContext) -> None:
    """Materialize each remote Zarr store as a PyNWB NWBFile."""
    backend = _backend()
    if backend != "s3fs":
        raise ValueError(f"NWBZarrIO does not support configured backend {backend!r}.")
    logger.debug(
        "Opening %d Zarr stores through NWBZarrIO and s3fs.",
        len(context.benchmark.data_sources[_SOURCE_TYPE]),
    )
    _open_files(context.benchmark.data_sources[_SOURCE_TYPE])


def clear_cache(context: neurodatabench.RunContext) -> None:
    """Declare that this implementation has no managed local cache."""
    logger.debug("No PyNWB Zarr cache to clear for %d paths.", len(context.benchmark.data_sources[_SOURCE_TYPE]))


def teardown(context: neurodatabench.RunContext) -> None:
    """Close NWBZarrIO handles and clear materialized state."""
    logger.debug("Closing NWBZarrIO handles for %d paths.", len(context.benchmark.data_sources[_SOURCE_TYPE]))
    _close_files()
#endregion


if __name__ == "__main__":
    settings = Settings()
    neurodatabench.main(
        implementation_id=settings.implementation_id,
        implementation_nwb_interface="pynwb/NWBZarrIO",
        implementation_object_store_backend=_backend(),
        implementation_local_cache=None,
        implementation_remote_cache=False,
        benchmark=settings.benchmark,
        setup=setup,
        clear_cache=clear_cache,
        submit_answers=submit_answers,
        teardown=teardown,
    )
