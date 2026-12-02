# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "altair",
#   "arro3-core",
#   "numpy",
#   "virtualizarr",
#   "xarray",
#   "obstore",
#   "obspec-utils",
#   "psutil",
#   "pydantic>=2.13.4",
#   "pydantic-settings>=2.14.1",
#   "neurodatabench",
# ]
# [tool.uv.sources]
# neurodatabench = { git = "https://github.com/bjhardcastle/neurodatabench" }
# ///


"""virtualizarr answers for the change detection benchmark questions."""

from __future__ import annotations

import obstore
import os
from obspec_utils.registry import ObjectStoreRegistry
from typing import Literal
from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import ZarrParser

import numpy as np
import pydantic_settings
import xarray as xr

import neurodatabench

logger = neurodatabench.get_logger(__name__)

_SOURCE_TYPE = "zarr"
_RUNNING_SPEED_DOWNLOAD_SAMPLES = 20_000
# variable-length string columns (vlen-utf8 filter) cannot be virtualized
_EVENTS_STRING_COLUMNS = [
    "event_type", "image_name", "lick_bouts", "lick_classification", "reward_type",
    "meaning", "value", "value_description",  # meanings_tables subgroups
]
_TRIALS_STRING_COLUMNS = ["HED", "change_image_name", "epoch_name", "initial_image_name"]


class Settings(pydantic_settings.BaseSettings):
    """Command-line and environment settings for the lazynwb runner."""

    model_config = pydantic_settings.SettingsConfigDict(
        cli_implicit_flags=True, cli_kebab_case=True, cli_parse_args=True, env_prefix="NDB_"
    )

    benchmark: Literal["change_detection_nwb_v0"] = "change_detection_nwb_v0"
    object_store_backend: Literal["obstore", "s3fs"] = "obstore"
    implementation_id: str = "virtualizarr"
    aws_region: str = "us-west-2"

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
                answer = _multisession_trials_hit_rate(context.benchmark.data_sources[_SOURCE_TYPE])
            case "max_running_speed":
                answer = _max_running_speed(context.benchmark.data_sources[_SOURCE_TYPE][0])
            case "multisession_mean_total_reward_volume":
                answer = _multisession_mean_total_reward_volume(context.benchmark.data_sources[_SOURCE_TYPE])
            case "change_detection_large_array":
                answer = _change_detection_large_array(context.benchmark.data_sources[_SOURCE_TYPE][0])
            case _:
                raise ValueError(f"Unsupported benchmark question: {question.id}")
        context.submit_answer(question.id, answer)


def _multisession_trials_hit_rate(nwb_paths: list[str]) -> float:
    """Fraction of `intervals/trials` rows that were hits across all sessions."""
    hit_sum = 0
    trial_count = 0
    for path in nwb_paths:
        trials = _get_virtual_dataset(
            path,
            "intervals/trials",
            loadable_variables=["hit"],
            skip_variables=_TRIALS_STRING_COLUMNS,
        )
        hit = np.asarray(trials["hit"].values, dtype=bool)
        hit_sum += hit.sum()
        trial_count += hit.size
    return float(hit_sum / trial_count)


def _max_running_speed(nwb_path: str) -> float:
    """Maximum running speed over the whole first session."""
    speed = _get_virtual_dataset(
        nwb_path,
        "processing/running/speed",
        loadable_variables=["data"],
    )
    return float(np.nanmax(np.asarray(speed["data"].values, dtype=np.float64)))


def _multisession_mean_total_reward_volume(nwb_paths: list[str]) -> float:
    """Average across sessions of each session's total `events/events` reward_volume."""
    session_totals: list[float] = []
    for nwb_path in nwb_paths:
        events = _get_virtual_dataset(
            nwb_path,
            "events/events",
            loadable_variables=["reward_volume"],
            skip_variables=_EVENTS_STRING_COLUMNS,
        )
        reward_volume = np.asarray(events["reward_volume"].values, dtype=np.float64)
        session_totals.append(float(np.nansum(reward_volume)))
        logger.debug("Session total reward_volume: %s", session_totals[-1])
    return float(np.mean(session_totals))


def _change_detection_large_array(nwb_path: str) -> float:
    """Mean of the first 20,000 samples of `processing/running/speed/data`."""
    speed = _get_virtual_dataset(
        nwb_path,
        "processing/running/speed",
        loadable_variables=["data"],
    )
    # data is lazily indexed, so only the sliced chunks are downloaded
    first_dim = speed["data"].dims[0]
    data = np.asarray(
        speed["data"].isel({first_dim: slice(0, _RUNNING_SPEED_DOWNLOAD_SAMPLES)}).values,
        dtype=np.float64,
    )
    return float(np.mean(data))
#endregion


#region Runtime Configuration
def _split_s3_uri(nwb_path: str) -> tuple[str, str]:
    """Split an S3 URI into bucket and key components."""
    if not nwb_path.startswith("s3://"):
        raise ValueError(f"Unsupported remote NWB path: {nwb_path}")
    bucket, key = nwb_path.removeprefix("s3://").split("/", maxsplit=1)
    return bucket, key


def _backend() -> str:
    """Return the requested virtualizarr object-store backend label."""
    return _settings().object_store_backend


def clear_cache(context: neurodatabench.RunContext) -> None:
    """Clear implementation-managed caches before timed benchmark phases."""
    logger.debug(
        "No local virtualizarr cache to clear for %d NWB paths.",
        len(context.benchmark.data_sources[_SOURCE_TYPE]),
    )


def _get_virtual_dataset(
    nwb_path: str,
    group_path: str,
    loadable_variables: list[str] | None = None,
    skip_variables: list[str] | None = None,
) -> xr.Dataset:
    """Open one group of an NWB-Zarr file on S3 as a virtualizarr dataset."""
    bucket, key = _split_s3_uri(nwb_path)
    bucket_url = f"s3://{bucket}"
    store = obstore.store.from_url(
        bucket_url, region=_settings().aws_region, skip_signature=True
    )
    registry = ObjectStoreRegistry({bucket_url: store})
    parser = ZarrParser(group=group_path, skip_variables=skip_variables)
    return open_virtual_dataset(
        url=f"{bucket_url}/{key}",
        parser=parser,
        registry=registry,
        loadable_variables=loadable_variables or [],
    )


def setup(context: neurodatabench.RunContext) -> None:
    """Configure virtualizarr before answering benchmark questions."""
    logger.debug("Preparing virtualizarr for %d NWB paths.", len(context.benchmark.data_sources[_SOURCE_TYPE]))
    os.environ.setdefault("AWS_REGION", _settings().aws_region)


def teardown(context: neurodatabench.RunContext) -> None:
    """Release process-level resources (nothing is cached, so this only logs)."""
    logger.debug("Tearing down virtualizarr for %d NWB paths.", len(context.benchmark.data_sources[_SOURCE_TYPE]))
#endregion


if __name__ == "__main__":
    settings = Settings()
    neurodatabench.main(
        implementation_id=settings.implementation_id,
        implementation_nwb_interface="virtualizarr",
        implementation_object_store_backend=_backend(),
        implementation_local_cache=None,
        implementation_remote_cache=False,
        benchmark=settings.benchmark,
        setup=setup,
        clear_cache=clear_cache,
        submit_answers=submit_answers,
        teardown=teardown,
    )
