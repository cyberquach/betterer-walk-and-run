#!/usr/bin/env python3
"""Makes the MotionBricks SOMA model loadable by DirectML.

DirectML's MatMul takes at most four dimensions; the model multiplies
[N, frames, 30, 3, 3] by [1, 1, 30, 3, 3] in four places. Each is rewritten as
a four-dimensional product with the leading dimensions folded together and
restored afterwards.

The result computes exactly what the original does. With --verify both are run
on the CPU with a walking request and compared.

    tools/patch_onnx_dml.py IN.onnx OUT.onnx [--verify]

The output is a modified MotionBricks-SOMA-RP-v1 and stays under the NVIDIA
Open Model License; see models/licenses.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

WIDE_MATMULS = ["/MatMul", "/MatMul_1", "/MatMul_2", "/MatMul_3"]


def patch(model):
    graph = model.graph
    nodes = list(graph.node)
    constants = {n.output[0]: n for n in nodes if n.op_type == "Constant"}
    graph.initializer.append(numpy_helper.from_array(np.array([-1, 30, 3, 3], np.int64), "iw_fold_shape"))
    out = []
    done = 0
    for n in nodes:
        if n.name in WIDE_MATMULS:
            if n.op_type != "MatMul" or len(n.input) != 2 or n.input[1] not in constants:
                raise SystemExit(f"{n.name} is not the MatMul expected")
            a, b = n.input
            tag = "iw" + n.name.replace("/", "_")
            # The constant side is stored already folded.
            value = numpy_helper.to_array(next(x for x in constants[b].attribute if x.name == "value").t)
            if value.shape != (1, 1, 30, 3, 3):
                raise SystemExit(f"{n.name} multiplies by {value.shape}, not the [1, 1, 30, 3, 3] expected")
            graph.initializer.append(numpy_helper.from_array(value.reshape(1, 30, 3, 3), tag + "_b"))
            out += [
                helper.make_node("Shape", [a], [tag + "_shape"], name=tag + "_shape"),
                helper.make_node("Reshape", [a, "iw_fold_shape"], [tag + "_a"], name=tag + "_fold"),
                helper.make_node("MatMul", [tag + "_a", tag + "_b"], [tag + "_y"], name=tag + "_matmul"),
                helper.make_node("Reshape", [tag + "_y", tag + "_shape"], list(n.output), name=tag + "_unfold"),
            ]
            done += 1
            continue
        out.append(n)
    if done != len(WIDE_MATMULS):
        raise SystemExit("this is not the model the patch was written for: some nodes were not found")
    del graph.node[:]
    graph.node.extend(out)
    del graph.value_info[:]  # shapes recorded for the old nodes
    model.producer_name = (model.producer_name + " + BettererWalkAndRun DirectML patch").strip()
    return model


def walking_request():
    """A request like the mod makes: four standing poses, targets a metre ahead, root only."""
    sys.path.insert(0, str(Path(__file__).parent))
    import mbref
    here = Path(__file__).parent
    skel = mbref.Skeleton.load(here / "soma_skeleton.json")
    stand = np.load(here / "soma_stand.npy")
    pose = mbref.Pose(stand[:3], stand[3:].reshape(30, 4))
    context = [pose.placed(0.0, [0, 0, 0.01 * i]) for i in range(4)]
    target = [pose.placed(0.3, [0.2, 0, 1.3 + 0.04 * i]) for i in range(4)]
    inputs, _ = mbref.encode(skel, context, target, pose_mask=[0, 0, 0, 0])
    return inputs


def run(path, inputs):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    # As the mod loads it: the highest level crashes ONNX Runtime on the half-precision model.
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    feed = {}
    for i in session.get_inputs():
        kind = np.float16 if "float16" in i.type else np.float32 if "float" in i.type else np.int32
        feed[i.name] = np.asarray(inputs[i.name]).astype(kind)
    return session.run(["pred_global_motions", "pred_num_tokens"], feed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    model = patch(onnx.load(args.source))
    onnx.checker.check_model(model)
    onnx.save(model, args.output)
    print(f"wrote {args.output}: {len(model.graph.node)} nodes")
    if args.verify:
        inputs = walking_request()
        a, at = run(args.source, inputs)
        b, bt = run(args.output, inputs)
        frames = int(at[0]) * 4
        diff = float(np.abs(a[0, :frames].astype(np.float64) - b[0, :frames].astype(np.float64)).max())
        print(f"tokens {int(at[0])} and {int(bt[0])}; largest difference over {frames} frames: {diff:g}")
        if int(at[0]) != int(bt[0]) or not diff <= 1e-4:
            raise SystemExit("the patched model does not compute what the original does")
        print("the patched model matches the original")


if __name__ == "__main__":
    main()
