"""Send a two-point synthetic cloud twice, with an optional odometry pose."""

import json
import math
import os
import struct

import pyarrow as pa
from dora import Node
from dora.header import Header

FIRST_STAMP_NS = 1_000_000_000
SECOND_STAMP_NS = 1_040_000_000


def _send_cloud(node: Node, cloud: pa.Array, seq: int, stamp: int) -> None:
    header = Header("rslidar", seq, stamp, "sample")
    node.send_output("cloud", cloud, header.to_metadata())


def _send_first_dynamic_cloud(node: Node, cloud: pa.Array) -> None:
    # Dora can schedule cloud ahead of pose even when the pose was sent first.
    # Wait for a publication before sending the next capture.
    for _ in range(5):
        _send_cloud(node, cloud, 0, FIRST_STAMP_NS)
        event = node.next(timeout=5.0)
        if event is None or event["type"] != "INPUT" or event["id"] != "diag":
            raise RuntimeError("Timed out waiting for transform diagnostics")
        diag = json.loads(bytes(event["value"]))
        if diag["out"] == 1:
            return
        if set(diag["drops"]) != {"no_pose"}:
            raise RuntimeError(f"First cloud failed: {diag}")
    raise RuntimeError("Pose did not arrive after five cloud attempts")


def main():
    """Send the test clouds and supply pose for the dynamic example."""
    node = Node()
    dynamic = os.environ.get("SEND_POSE") == "1"
    if dynamic:
        q = math.sqrt(0.5)
        pose = pa.array(
            [
                {
                    "position": {"x": 1.0, "y": 2.0, "z": 0.5},
                    "orientation": {"w": q, "x": 0.0, "y": 0.0, "z": q},
                }
            ]
        )
        header = Header("odom", 0, FIRST_STAMP_NS, "sample", child_frame="base_footprint")
        node.send_output("pose", pose, header.to_metadata())

    cloud_type = pa.struct(
        [("points", pa.large_binary()), ("width", pa.uint32()), ("height", pa.uint32())]
    )
    packed = struct.pack("<8f", 0.0, 0.0, 0.0, 7.0, 1.0, -2.0, 0.5, 42.0)
    cloud = pa.array([{"points": packed, "width": 2, "height": 1}], type=cloud_type)
    if dynamic:
        _send_first_dynamic_cloud(node, cloud)
    else:
        _send_cloud(node, cloud, 0, FIRST_STAMP_NS)
    _send_cloud(node, cloud, 1, SECOND_STAMP_NS)


if __name__ == "__main__":
    main()
