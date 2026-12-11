"""The dora node loop. Configuration is read and checked before the first message."""

import json
import os
import re
import time
from collections import Counter
from typing import NamedTuple

import pyarrow as pa
from dora import Node
from dora.header import Header

from dora_frame_transform.core import (
    Calibration,
    cloud_from_arrow,
    cloud_to_arrow,
    on_pose,
    process,
)

ITEM_STEP = {"xyz": 3, "xyzi": 4}
DIAG_FRAME = "none"


def config():
    """Load the calibration, target frame, point layout and diagnostic interval."""
    extrinsics = Calibration.load(os.environ["DORA_FRAMES"], os.environ["DORA_EXTRINSICS"])
    target = os.environ["TARGET_FRAME"]
    if extrinsics.frames.kind(target) == "none":
        raise SystemExit("TARGET_FRAME is 'none', which has no spatial meaning")
    fields = os.environ.get("POINT_FIELDS", "xyzi")
    if fields not in ITEM_STEP:
        raise SystemExit(f"POINT_FIELDS must be one of {sorted(ITEM_STEP)}, got {fields!r}")
    return extrinsics, target, ITEM_STEP[fields], int(os.environ.get("DIAG_EVERY", "10"))


def node_id() -> str:
    """Read the dataflow node ID used as the diagnostic source.

    Dora sets DORA_NODE_CONFIG when spawning the node. NODE_ID can override the ID.
    """
    forced = os.environ.get("NODE_ID")
    if forced:
        return forced
    found = re.search(
        r"^node_id:\s*['\"]?([^'\"\s]+)", os.environ.get("DORA_NODE_CONFIG", ""), re.MULTILINE
    )
    if not found:
        raise SystemExit(
            "cannot find this node's node id: neither DORA_NODE_CONFIG nor NODE_ID "
            "names it, so its diagnostics would be unattributable"
        )
    return found.group(1)


class Diag:
    """Accumulate diagnostic counters and emit them with a contract header.

    Point, byte and processing-time counters cover one reporting interval.
    Input, output and drop counts are cumulative.
    """

    def __init__(self, source: str, every: int):
        """Initialize the counters for this diagnostic source."""
        self.source, self.every = source, every
        self.n_in, self.seq, self.drops = 0, 0, Counter()
        self.items = self.bytes = self.proc_ns = 0

    def observe(self, *, items: int, nbytes: int, proc_ns: int, drops) -> None:
        """Record one cloud and any associated drop."""
        self.n_in += 1
        self.items += items
        self.bytes += nbytes
        self.proc_ns += proc_ns
        self.drops.update(drops)

    def drop(self, label: str) -> None:
        """Record a drop outside cloud processing."""
        self.drops[label] += 1

    def due(self) -> bool:
        """Return whether the reporting interval ended."""
        return self.n_in > 0 and self.n_in % self.every == 0

    def message(self, *, out: int, now_ns: int | None = None):
        """Build a diagnostic event and reset the interval counters."""
        payload = {
            "in": self.n_in,
            "out": out,
            "drops": dict(self.drops),
            "items": self.items,
            "bytes": self.bytes,
            "proc_ns": self.proc_ns,
        }
        header = Header(
            DIAG_FRAME, self.seq, time.time_ns() if now_ns is None else now_ns, self.source
        )
        self.seq += 1
        self.items = self.bytes = self.proc_ns = 0
        blob = json.dumps(payload).encode()
        return pa.array(list(blob), type=pa.uint8()), header.to_metadata()


class CloudResult(NamedTuple):
    """Carry the outcome of one cloud input event."""

    moved: object
    out: Header | None
    drops: dict
    error: Exception | None
    items: int = 0


def on_cloud(value, metadata, *, step, extrinsics, target, take, pose) -> CloudResult:
    """Decode and transform one cloud input event.

    Report bad_frame for an absent or unusable frame, bad_header for a
    header parse failure and malformed for a payload that fails decoding.
    The result includes the number of decoded points.
    """
    frame = metadata.get("frame_id") if isinstance(metadata, dict) else None
    if not isinstance(frame, str) or not frame:
        return CloudResult(
            None, None, {"bad_frame": 1}, ValueError(f"cloud carries no frame_id (got {frame!r})")
        )
    try:
        header = Header.from_metadata(metadata)
    except ValueError as error:
        return CloudResult(None, None, {"bad_header": 1}, error)
    try:
        points = cloud_from_arrow(value, step)
    except ValueError as error:
        return CloudResult(None, None, {"malformed": 1}, error)
    try:
        moved, out, drops = process(
            points, header, extrinsics=extrinsics, target_frame=target, take_seq=take, pose=pose
        )
    except ValueError as error:  # tf.FrameError is a ValueError
        return CloudResult(None, None, {"bad_frame": 1}, error, len(points))
    return CloudResult(moved, out, drops, None, len(points))


def main():
    """Run the frame transform node in a Dora dataflow."""
    extrinsics, target, step, diag_every = config()
    diag = Diag(node_id(), diag_every)
    node = Node()
    pose, seq = None, 0
    logged = set()

    def take():
        nonlocal seq
        seq += 1
        return seq - 1

    for event in node:
        if event["type"] != "INPUT":
            continue
        if event["id"] == "pose":
            try:
                pose = on_pose(event["value"], event["metadata"], extrinsics.frames)
            except ValueError:
                diag.drop("bad_pose")
            continue
        if event["id"] != "cloud":
            continue
        started = time.perf_counter_ns()
        r = on_cloud(
            event["value"],
            event["metadata"],
            step=step,
            extrinsics=extrinsics,
            target=target,
            take=take,
            pose=pose,
        )
        proc_ns = time.perf_counter_ns() - started
        if r.error is not None:
            for label in r.drops.keys() - logged:  # log the first drop of each kind
                node.log("info", f"dropping clouds as {label}: {r.error}")
                logged.add(label)
        if r.moved is not None:
            node.send_output("cloud", cloud_to_arrow(r.moved), r.out.to_metadata())
        diag.observe(
            items=r.items,
            nbytes=getattr(event["value"], "nbytes", 0),
            proc_ns=proc_ns,
            drops=r.drops,
        )
        if diag.due():
            blob, metadata = diag.message(out=seq)
            node.send_output("diag", blob, metadata)


if __name__ == "__main__":
    main()
