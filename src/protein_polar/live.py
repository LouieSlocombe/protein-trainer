"""Turn frames of live model trials into candidates for training acquisition."""

from collections.abc import Iterator

import numpy as np

from .discover import Discovery
from .dynamics import trial_frames
from .fit import replay_exclusions
from .fragment import DESCRIPTOR_VERSION, family
from .jobs import protocol_id
from .prepare import prepared
from .storage import Row, Run, read, save


def sites(auto: Discovery | None, state: Row, frame: Row) -> Iterator[Row]:
    """Use the ordinary sites, centred on the failure for precursor frames."""
    if auto is None:
        yield from state["sites"]
        return
    found = False
    for group in dict.fromkeys(auto.owner[i] for i in frame.get("focus", [])):
        if group in auto.centers:
            found = True
            yield from auto.around(group, frame)
    if not found:
        yield from auto.sites(frame)


def live_candidates(run: Run, model: str, rejected: list[Row]) -> Iterator[Row]:
    """Extract families, skipping copies of labelled or held-out geometries."""
    state = prepared(run)
    scaling = read(run.out / "selection/scaling.json")
    if scaling.get("descriptor_version") != DESCRIPTOR_VERSION:
        raise ValueError(
            "The selection uses another descriptor. Choose a new --run-dir"
        )
    mean, scale = np.array(scaling["mean"]), np.array(scaling["scale"])
    blocked = replay_exclusions(run, protocol_id(run))
    auto = None if state["sites"] else Discovery(run, state)
    for replica in run.cfg.sampling.split_by_replica["train"]:
        for frame in trial_frames(run, model, replica):
            for site in sites(auto, state, frame):
                entry = {
                    "frame_id": frame["frame_id"],
                    "site": site["name"],
                    "fragment_class": site["category"],
                }
                try:
                    item = family(run, state, frame, site)
                except ValueError as error:
                    rejected.append({**entry, "reason": str(error)})
                    continue
                samples = item.pop("samples")
                if any(blocked.matches(s["species"], s["pos"]) for s in samples):
                    rejected.append({**entry, "reason": "Known geometry"})
                    continue
                # Later frames of the same trial can repeat a structure too.
                for sample in samples:
                    blocked.add(sample)
                path = run.out / "fragments" / (item["family_id"] + ".json")
                save(path, {"samples": samples})
                yield {
                    **item,
                    "trial": model,
                    "precursor": "focus" in frame,
                    "features": (
                        (np.array(item["descriptor"]) - mean) / scale
                    ).tolist(),
                }
