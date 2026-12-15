"""
Split the attention of the static stage-2 graphs into query chunks (exactly the same math),
so no attention tensor exceeds ~24 x 492 x 1968. The full 24 x 1968 x 1968 fp16 score
tensor (186 MB) gives wrong results on the Hexagon HTP; stages 0/1 (<= 38 MB) are fine.

  python onnx_npu/chunk_attention.py --stage 2 --chunks 4

Reads  dit_onnx/block_XX_s2.onnx  (weights stay in block_XX.onnx.data)
Writes dit_onnx/block_XX_c_s2.onnx and checks blocks 0 and 17 against the original on CPU.
"""
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
IN_NAMES = ["x", "c", "temb", "bias", "cos", "sin"]


def chunk_graph(src, dst, chunks):
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    sms = [n for n in g.node if n.op_type == "Softmax"]
    assert len(sms) == 1, f"expected 1 Softmax, found {len(sms)}"
    sm = sms[0]
    add = prod[sm.input[0]]
    assert add.op_type == "Add" and "bias" in add.input, add.op_type
    pre = prod[[i for i in add.input if i != "bias"][0]]
    removed = [add, sm]
    scale = None
    if pre.op_type == "Mul":
        a, b = pre.input
        mm1, scale = (prod[a], b) if a in prod and prod[a].op_type == "MatMul" else (prod[b], a)
        removed.append(pre)
    else:
        mm1 = pre
    assert mm1.op_type == "MatMul", mm1.op_type
    removed.append(mm1)
    q_name, kt_name = mm1.input
    (mm2,) = cons[sm.output[0]]
    assert mm2.op_type == "MatMul"
    removed.append(mm2)
    v_name, out_name = mm2.input[1], mm2.output[0]
    for n in removed[:-1]:
        assert len(cons.get(n.output[0], [])) == 1, f"{n.name} output reused"

    S = [d.dim_value for d in next(i for i in g.input if i.name == "bias").type.tensor_type.shape.dim][2]
    assert S > 0, "graph must be static"
    edges = np.linspace(0, S, chunks + 1).round().astype(np.int64)

    inits = [numpy_helper.from_array(np.array([2], np.int64), "chk_axes")]
    new = []
    outs = []
    for k in range(chunks):
        a, b = int(edges[k]), int(edges[k + 1])
        inits += [numpy_helper.from_array(np.array([a], np.int64), f"chk_st{k}"),
                  numpy_helper.from_array(np.array([b], np.int64), f"chk_en{k}")]
        p = f"chk{k}_"
        new += [helper.make_node("Slice", [q_name, f"chk_st{k}", f"chk_en{k}", "chk_axes"], [p + "q"]),
                helper.make_node("MatMul", [p + "q", kt_name], [p + "s"])]
        last = p + "s"
        if scale is not None:
            new.append(helper.make_node("Mul", [last, scale], [p + "ss"]))
            last = p + "ss"
        new += [helper.make_node("Slice", ["bias", f"chk_st{k}", f"chk_en{k}", "chk_axes"], [p + "b"]),
                helper.make_node("Add", [last, p + "b"], [p + "sb"]),
                helper.make_node("Softmax", [p + "sb"], [p + "p"], axis=-1),
                helper.make_node("MatMul", [p + "p", v_name], [p + "o"])]
        outs.append(p + "o")
    new.append(helper.make_node("Concat", outs, [out_name], axis=2))

    rm = {id(n) for n in removed}
    nodes = []
    for n in g.node:
        if n is mm2:
            nodes += new
        elif id(n) not in rm:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    g.initializer.extend(inits)
    del g.value_info[:]
    onnx.save_model(m, dst)
    return S, edges.tolist()


def check(d, i, stage):
    case = np.load(os.path.join(d, f"case_s{stage}.npz"))
    feed = {k: case[k].astype(np.float32) for k in IN_NAMES}
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    a = ort.InferenceSession(os.path.join(d, f"block_{i:02d}_s{stage}.onnx"), so,
                             providers=["CPUExecutionProvider"]).run(None, feed)[0]
    b = ort.InferenceSession(os.path.join(d, f"block_{i:02d}_c_s{stage}.onnx"), so,
                             providers=["CPUExecutionProvider"]).run(None, feed)[0]
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "dit_onnx"))
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--chunks", type=int, default=4)
    args = ap.parse_args()
    nb = 18
    for i in range(nb):
        S, edges = chunk_graph(os.path.join(args.dir, f"block_{i:02d}_s{args.stage}.onnx"),
                               os.path.join(args.dir, f"block_{i:02d}_c_s{args.stage}.onnx"),
                               args.chunks)
        print(f"block {i:02d}: attention split at {edges} (S={S})", flush=True)
    for i in (0, nb - 1):
        err = check(args.dir, i, args.stage)
        print(f"check block {i:02d}: chunked vs original on CPU rel.err = {err:.2e}", flush=True)
        if err > 1e-4:
            raise SystemExit("MISMATCH")


if __name__ == "__main__":
    main()
