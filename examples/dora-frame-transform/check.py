"""Check the real Dora outputs and exit with an error on a mismatch."""

import json
import os

import numpy as np
from dora import Node
from dora.header import Header
from source import FIRST_STAMP_NS, SECOND_STAMP_NS

from dora_frame_transform.core import cloud_from_arrow

EXPECTED_POINTS = {
    "base_link": [[0.25, 0.0, 0.25, 7.0], [1.25, -2.0, 0.75, 42.0]],
    "odom": [[1.0, 2.25, 0.85, 7.0], [3.0, 3.25, 1.35, 42.0]],
}


def main():
    """Verify two clouds and the interval diagnostics from the transform node."""
    target = os.environ["EXPECTED_FRAME"]
    headers = []
    diagnostics = []
    for event in Node():
        if event["type"] != "INPUT":
            continue
        header = Header.from_metadata(event["metadata"])
        if event["id"] == "cloud":
            points = cloud_from_arrow(event["value"], 4)
            np.testing.assert_allclose(points, EXPECTED_POINTS[target], rtol=0, atol=1e-6)
            headers.append(header)
        elif event["id"] == "diag":
            payload = json.loads(bytes(event["value"]))
            assert (header.frame_id, header.seq, header.source, header.validity) == (
                "none",
                len(diagnostics),
                "ft",
                "ok",
            )
            assert header.stamp_ns > 0
            assert payload["bytes"] >= 16 * payload["items"] and payload["proc_ns"] > 0, payload
            diagnostics.append(payload)

    assert headers == [
        Header(target, 0, FIRST_STAMP_NS, "sample"),
        Header(target, 1, SECOND_STAMP_NS, "sample"),
    ], (headers, diagnostics)
    assert diagnostics, "Expected diagnostics from the transform node"
    diag = diagnostics[-1]
    assert diag["out"] == 2, diag
    if target == "base_link":
        assert len(diagnostics) == 1, diagnostics
        assert (diag["in"], diag["items"], diag["drops"]) == (2, 4, {}), diag
    else:
        assert len(diagnostics) == diag["in"] and 2 <= diag["in"] <= 6, diagnostics
        retries = diag["in"] - 2
        assert diag["drops"] == ({"no_pose": retries} if retries else {}), diag
        assert all(period["items"] == 2 for period in diagnostics), diagnostics
    print(f"Verified two {target} clouds, capture headers, and diagnostics.")


if __name__ == "__main__":
    main()
