# dora-frame-transform

Transform a point cloud into a target frame, statically or composed with a pose.

## Behavior

The node resolves a route from the incoming `frame_id` to `TARGET_FRAME` using
the frame dictionary and the robot's extrinsics. A static route requires only
`cloud`. A route that crosses one dynamic edge also uses the latest successfully
decoded `pose`. The pose is the transform from its child frame
(`child_frame` in the header) into its parent frame (`frame_id`). Static
extrinsics use the same direction convention, with each entry giving the
pose of the child in its parent. Dora's frame contract validates the frame
dictionary, extrinsics, and pose coverage. The runtime `dora-pose-tree` tree
composes and inverts the validated edges and applies the resulting transform
to XYZ. It keeps the effective pose in arrival order, including when capture
stamps arrive out of order.

In the example dictionary, `base_link` is the mounted body frame,
`base_footprint` is its ground projection, `odom` is the continuous odometric
frame and `map` is the fixed world frame. The sample pose gives
`base_footprint` in `odom`. A route from `rslidar` to `map` in this dictionary
would cross two dynamic edges and requires a different frame configuration
or a different upstream transform.

## Ports and metadata

| Port | Direction | Contract |
| --- | --- | --- |
| `cloud` | Required input | `std/media/v1/PointCloud[fields=xyzi]`. The input's `frame_id` names its actual frame. |
| `pose` | Optional input | `std/math/v1/Pose`. The parent is `frame_id` and the child is `child_frame`. The Arrow struct carries `position` (`x/y/z`, in meters) and `orientation` (unit quaternion, read by the field names `x/y/z/w`). |
| `cloud` | Output | `std/media/v1/PointCloud[fields=xyzi]`. The header carries `frame_id=TARGET_FRAME`, the input `stamp_ns` and `source`, and a strictly increasing output `header_seq`. |
| `diag` | Output | JSON encoded as an Arrow `uint8` array. The header uses frame `none`, the node ID as `source`, a separate sequence, and the current wall-clock time in nanoseconds. |

A cloud arrives as a one-row Arrow struct with `points` (`large_binary`) and
`width` and `height` (`uint32`). In the default `xyzi` layout, each packed
little-endian float32 record contains XYZ in meters followed by intensity.
The payload must hold exactly `width * height` records of the configured
width. The transform updates XYZ, preserves point count and intensity,
and emits a flat cloud with `width` equal to the point count and `height=1`.

Use capture timestamps in nanoseconds from the same clock domain for `cloud`
and `pose`. When an otherwise valid cloud uses a valid pose more than 100 ms
away in either direction, the node publishes the transformed points with
`validity=stale` and `reason=stale_pose`. Exactly 100 ms keeps the output valid.
A degraded cloud retains its validity and reason. For a valid cloud that
uses a degraded pose, the output inherits the pose validity and its reason
with a `pose_` prefix.

Clouds that cannot be transformed are dropped. Diagnostics count
`bad_frame` (absent, unknown or unusable frame), `no_pose`, `bad_header`,
`malformed` (cloud decoding or layout) and `bad_pose`. A pose that fails
decoding leaves the previous pose available. The `diag` payload contains
running totals `in`, `out` and `drops`, plus `items` (decoded points),
`bytes` and `proc_ns` for the reporting interval.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `TARGET_FRAME` | Required | Spatial frame for the output cloud. |
| `DORA_FRAMES` | Required | Path to the version 1.1.0 frame dictionary. |
| `DORA_EXTRINSICS` | Required | Path to the robot's extrinsics. |
| `POINT_FIELDS` | `xyzi` | Packed point layout. The inherited `xyz` option requires matching three-float input and output layouts. The supplied manifest and examples declare `xyzi`. |
| `DIAG_EVERY` | `10` | Positive interval in received clouds between diagnostics. |
| `NODE_ID` | Dora node ID | Optional override of the diagnostic source. |

Set `DORA_FRAMES` and `DORA_EXTRINSICS` in the dataflow. The experiment's
manifest validator reserves the `DORA_*` prefix. When the dataflow declares
`frames:`, use the same dictionary and calibration files there and in the
node environment. Declare the producer's output frame and the transform's
`output_frames.cloud: env:TARGET_FRAME` so `dora validate` can resolve the
route before launch. A route that needs a dynamic edge must have a wired
`std/math/v1/Pose` input. The node checks the actual frame and payload at runtime.

## Install and run the examples

Use Python 3.11 or newer and a matched Dora Python API and CLI with support
for the frame contract. The source reference is
[`dora@89d8f7a`][dora-source] on `exp/contract-core` (Dora 1.1.0). Install
from that revision to reproduce the Ubuntu checks. Building Dora from source
requires Rust 1.95 or newer. The PyPI `dora-rs` 1.1.0 and 1.2.0 wheels tested
on Ubuntu lack `dora.transform` and `dora.header`. Both bindings are present
in the wheel built from the experiment revision. The supported dependency
is tracked in [Dora #14][shared-bindings].

Install `dora-pose-tree` 0.1.x before installing the node. The commands below
use the verified Linux x86-64 wheel from [the TF v0.1.0 release][tf-release].
Linux ARM64 users can use its corresponding wheel. For a source build, use
the same tag and install its `crates/dora-pose-tree-py/` Python project.

Start the following commands in `node-hub/dora-frame-transform/`. The
example assumes `dora-contract-core/` sits alongside `dora-hub/`. Adjust
`O02_DORA_SRC` relative to the node directory if your layout differs. The
dataflows in [`examples/dora-frame-transform/`](../../examples/dora-frame-transform/)
use `dora-frame-transform` from the activated virtual environment.
The experimental CLI probes `uv` before searching the shell's PATH.
The Ubuntu run commands below use a PATH scoped to the pip environment
and the system binaries so that the CLI and nodes use the same Dora build.

```bash
O02_DORA_SRC=../../../dora-contract-core
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install "$O02_DORA_SRC/apis/python/node"
O02_TF_RELEASE=https://github.com/dorobot-org/dora-pose-tree/releases/download/v0.1.0
O02_TF_WHEEL=dora_pose_tree-0.1.0-cp310-abi3-manylinux_2_28_x86_64.whl
O02_TF_SHA256=0524155db2c2398ff1cd9373bc658f9a3b1d58c0f35aca49458195f3652ee24b
python -m pip install "$O02_TF_RELEASE/$O02_TF_WHEEL#sha256=$O02_TF_SHA256"
python -m pip install --group dev .
python -c 'from dora import transform; from dora.header import Header; from dora_pose_tree import PoseTree'
python -m pytest -q
python -m ruff check .

cargo install --locked --path "$O02_DORA_SRC/binaries/cli" --root "$VIRTUAL_ENV"
dora validate --node-manifest dora-node.yml

cd ../../examples/dora-frame-transform
dora validate dataflow.yml
dora validate dataflow_dynamic.yml
env PATH="$VIRTUAL_ENV/bin:$(getconf PATH)" dora run dataflow.yml
env PATH="$VIRTUAL_ENV/bin:$(getconf PATH)" dora run dataflow_dynamic.yml
```

The static example transforms `rslidar` to `base_link` with the lidar
mount. The dynamic example transforms `rslidar` to `odom` via the lidar and
body mounts, followed by a positive 90° rotation about Z and the translation
`[1, 2, 0.5]` m supplied by the odometry pose. Each flow sends the same two
points for two captures and checks both cloud messages, their headers, and
diagnostics. The dynamic example reads `diag` before sending the second
capture. It retries the first capture if the scheduler delivers it before
the pose, and checks that any startup drops are counted as `no_pose`.

| Frame | Point 1 (XYZI) | Point 2 (XYZI) |
| --- | --- | --- |
| `rslidar` (input) | `[0, 0, 0, 7]` | `[1, -2, 0.5, 42]` |
| `base_link` (static) | `[0.25, 0, 0.25, 7]` | `[1.25, -2, 0.75, 42]` |
| `odom` (dynamic) | `[1, 2.25, 0.85, 7]` | `[3, 3.25, 1.35, 42]` |

Both runs should print `Verified two <frame> clouds, capture headers, and diagnostics.`
The output headers keep the sample capture stamps `1000000000` and
`1040000000` in nanoseconds, with output sequences `0` and `1`.
The examples use the test fixtures and generated data, with no external
data downloads.

[dora-source]: https://github.com/dorarobotics-dev/dora/tree/89d8f7a98ae2d712756ae2f460b901a3b38ecca2/nodes/frame-transform
[shared-bindings]: https://github.com/dorarobotics-dev/dora/issues/14
[tf-release]: https://github.com/dorobot-org/dora-pose-tree/releases/tag/v0.1.0
