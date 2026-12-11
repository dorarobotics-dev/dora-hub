"""Change the frame a point cloud is expressed in, explicitly and checked.

`dora validate` has already confirmed that the calibration holds a route from
the input frame to TARGET_FRAME, or that a pose input is wired when the route
crosses one dynamic edge. Only x, y, z move; intensity, capture stamp and
source pass through, because the cloud still describes the same instant from
the same sensor.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import pyarrow as pa
from dora import transform as tf
from dora.header import Header, derive
from dora_pose_tree import Pose3, PoseTree
from ruamel.yaml import YAML

POSE_MAX_AGE_MS = 100


@dataclass(frozen=True)
class Pose:
    """A decoded pose and its capture header."""

    transform: tf.Transform
    header: Header
    rigid_pose: Pose3

    @property
    def edge(self) -> tuple[str, str]:
        """Return the parent and child in PoseTree order."""
        return self.transform.dst, self.transform.src


class Calibration:
    """Load the Dora frame contract and apply its routes through a PoseTree."""

    def __init__(
        self,
        contract: tf.Extrinsics,
        frame_names: tuple[str, ...],
        mounts: tuple[tuple[str, str, Pose3], ...],
    ) -> None:
        """Register validated frames and mounts in the runtime tree."""
        self._contract = contract
        self.frames = contract.frames
        self.path = contract.path
        self._frame_names = frame_names
        self._mounts = mounts
        self._tree = self._new_tree()
        self._active_pose: Pose | None = None

    @classmethod
    def load(cls, frames_path: str, extrinsics_path: str) -> Self:
        """Validate the existing calibration files and register their poses."""
        frames = tf.FrameDict.load(frames_path)
        contract = tf.Extrinsics.load(extrinsics_path, frames)
        yaml = YAML(typ="safe")
        names = tuple(frame["name"] for frame in yaml.load(Path(frames_path))["frames"])
        mounts = tuple(
            (edge["parent"], edge["child"], Pose3(edge["translation_m"], edge["rotation_xyzw"]))
            for edge in yaml.load(Path(extrinsics_path))["transforms"]
        )
        return cls(contract, names, mounts)

    def _new_tree(self) -> PoseTree:
        tree = PoseTree(
            max_frames=len(self._frame_names),
            max_static_edges=len(self._mounts),
            max_static_history=1,
            max_dynamic_edges=1,
            max_samples_per_edge=1,
        )
        for name in self._frame_names:
            tree.frame(name)
        for parent, child, pose in self._mounts:
            tree.set_static(parent, child, pose)
        return tree

    def _set_latest_pose(self, pose: Pose) -> None:
        if self._active_pose is pose:
            return
        tree = self._tree
        if self._active_pose is not None and self._active_pose.edge != pose.edge:
            # Keep only the current dynamic edge. Reuse the mounts on an edge change.
            tree = self._new_tree()
        # A fixed internal timestamp replaces the previous sample in arrival order.
        # The capture stamp stays in the header for the O-02 age check.
        tree.set(*pose.edge, 0, pose.rigid_pose)
        self._tree = tree
        self._active_pose = pose

    def apply(
        self, points: np.ndarray, source: str, target: str, pose: Pose | None
    ) -> tuple[np.ndarray | None, bool]:
        """Check the Dora route and transform XYZ through the runtime tree."""
        placement, used_pose = tf.resolve(
            self._contract, source, target, pose.transform if pose else None
        )
        if placement is None:
            return None, False
        if used_pose:
            assert pose is not None
            self._set_latest_pose(pose)
        # XYZI records make the XYZ slice strided. PoseTree takes a contiguous array.
        xyz = np.array(points[:, :3], dtype=np.float32, order="C", copy=True)
        self._tree.transform_points(target, source, 0, xyz, mode="latest", inplace=True)
        moved = np.array(points, dtype="<f4", order="C", copy=True)
        moved[:, :3] = xyz
        return moved, used_pose


def _first_row(value, what: str):
    """The single row of a one-row arrow message, as a dict. ValueError otherwise."""
    if isinstance(value, (pa.Array, pa.ChunkedArray)):
        if len(value) == 0:
            raise ValueError(f"{what} message is empty")
        value = value[0].as_py()
    if not isinstance(value, dict):
        raise ValueError(f"{what} message must be a struct, got {type(value).__name__}")
    return value


def cloud_from_arrow(value, item_step: int) -> np.ndarray:
    """Decode the packed cloud as an (n, item_step) float32 array.

    Raise ValueError unless the buffer holds width * height records of item_step floats.
    """
    row = _first_row(value, "cloud")
    missing = [k for k in ("points", "width", "height") if row.get(k) is None]
    if missing:
        raise ValueError(f"cloud message is missing {missing}")
    raw, width, height = row["points"], row["width"], row["height"]
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError(f"cloud points must be binary, got {type(raw).__name__}")
    for name, n in (("width", width), ("height", height)):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"cloud {name} must be an int >= 0, got {n!r}")
    if len(raw) % 4:
        raise ValueError(f"{len(raw)} bytes is not a whole number of float32 values")
    flat = np.frombuffer(raw, dtype="<f4")
    if flat.size % item_step:
        raise ValueError(f"{flat.size} floats is not a whole number of {item_step}-float points")
    n_points = flat.size // item_step
    if width * height != n_points:
        raise ValueError(
            f"cloud width*height is {width}*{height} = {width * height} points, but {flat.size} floats "
            f"at {item_step} floats per point is {n_points}; the point layout does not match POINT_FIELDS"
        )
    return flat.reshape(-1, item_step)


def cloud_to_arrow(points: np.ndarray) -> pa.Array:
    """Encode the transformed points as a flat Arrow point cloud."""
    p = np.ascontiguousarray(points, dtype="<f4")
    return pa.array(
        [{"points": p.tobytes(), "width": len(p), "height": 1}],
        type=pa.struct(
            [("points", pa.large_binary()), ("width", pa.uint32()), ("height", pa.uint32())]
        ),
    )


def on_pose(value, metadata, frames) -> Pose:
    """Decode one pose from an input event.

    Raise ValueError on a bad message so the caller can keep the previous pose.
    """
    header = Header.from_metadata(metadata)
    child = header.child_frame
    if child is None:
        raise ValueError(
            "a pose message needs a 'child_frame' metadata entry naming the frame whose pose it is"
        )
    row = _first_row(value, "pose")
    values = []  # read by name, never by position
    for part, keys in (("position", "xyz"), ("orientation", "xyzw")):
        group = row.get(part)
        if not isinstance(group, dict):
            raise ValueError(f"pose message has no {part!r} struct")
        for key in keys:
            v = group.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"pose {part}.{key} must be a number, got {v!r}")
            if not math.isfinite(v):
                raise ValueError(f"pose {part}.{key} must be finite, got {v!r}")
            values.append(float(v))
    transform = tf.pose_transform(values, header.frame_id, child, frames)
    return Pose(transform, header, Pose3(values[:3], values[3:]))


def _pose_quality(cloud: Header, pose: Pose, max_age_ms: int) -> tuple[str, str | None]:
    if pose.header.validity != "ok":
        return pose.header.validity, f"pose_{pose.header.reason}"
    if abs(cloud.stamp_ns - pose.header.stamp_ns) > max_age_ms * 1_000_000:
        return "stale", "stale_pose"
    return "ok", None


def process(
    points: np.ndarray,
    header: Header,
    *,
    extrinsics: Calibration,
    target_frame: str,
    take_seq: Callable[[], int],
    pose: Pose | None = None,
    max_age_ms: int = POSE_MAX_AGE_MS,
) -> tuple[np.ndarray | None, Header | None, dict[str, int]]:
    """Transform one cloud and derive its output header.

    Return a counted drop if the route needs a pose that has yet to arrive.
    The input supplies the output's stamp and source. Raise tf.FrameError
    on a frame fault so the caller can count it as bad_frame.
    """
    moved, used_pose = extrinsics.apply(points, header.frame_id, target_frame, pose)
    if moved is None:
        return None, None, {"no_pose": 1}
    validity, reason = header.validity, header.reason
    if used_pose and validity == "ok":
        validity, reason = _pose_quality(header, pose, max_age_ms)
    out = derive([header], target_frame, take_seq(), validity, reason)
    return moved, out, {}
