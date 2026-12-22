import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

ROOT = Path("/Users/ql/.gemini/antigravity/scratch/cpu-asr-lab")
SRC = ROOT / "models/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03/encoder-epoch-99-avg-1.int8.onnx"
OUT_V2 = ROOT / "opt_models/xasr_encoder_v2_fast.int8.onnx"
LIB_SO = ROOT / "cpp/build/libort_xasr_ops.dylib"


def prune_dead(graph: onnx.GraphProto) -> tuple[int, int]:
    """Remove nodes & initializers unreachable from graph outputs."""
    by_out = {}
    for n in graph.node:
        for o in n.output:
            if o:
                by_out[o] = n

    needed_tensors = set(o.name for o in graph.output)
    needed_nodes = set()
    stack = list(needed_tensors)

    def scan_subgraph(sg: onnx.GraphProto, outer_needed: set[str]):
        sub_outputs = {o for n in sg.node for o in n.output if o}
        sub_inputs = set()
        for n in sg.node:
            for i in n.input:
                if i:
                    sub_inputs.add(i)
            for a in n.attribute:
                if a.g.ByteSize():
                    scan_subgraph(a.g, outer_needed)
                for g2 in a.graphs:
                    scan_subgraph(g2, outer_needed)
        for inp in sub_inputs:
            if inp not in sub_outputs:
                outer_needed.add(inp)

    while stack:
        t = stack.pop()
        n = by_out.get(t)
        if n is None or id(n) in needed_nodes:
            continue
        needed_nodes.add(id(n))
        for i in n.input:
            if i and i not in needed_tensors:
                needed_tensors.add(i)
                stack.append(i)
        ext = set()
        for a in n.attribute:
            if a.g.ByteSize():
                scan_subgraph(a.g, ext)
            for g2 in a.graphs:
                scan_subgraph(g2, ext)
        for i in ext:
            if i and i not in needed_tensors:
                needed_tensors.add(i)
                stack.append(i)

    orig_nodes = len(graph.node)
    orig_inits = len(graph.initializer)
    kept_nodes = [n for n in graph.node if id(n) in needed_nodes]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    kept_inits = [init for init in graph.initializer if init.name in needed_tensors]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    return orig_nodes - len(kept_nodes), orig_inits - len(kept_inits)


def build_const_map(graph: onnx.GraphProto) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    consts = {}
    for n in graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    return inits, consts


def rewrite_conv_core(m: onnx.ModelProto, fast_simd: bool) -> int:
    g = m.graph
    inits, consts = build_const_map(g)
    by_name = {n.name: n for n in g.node}

    def val(k):
        return inits.get(k, consts.get(k))

    # Find all conv_module prefixes
    prefixes = []
    for n in g.node:
        if n.name.endswith("/conv_module1/in_proj/Add") or n.name.endswith("/conv_module2/in_proj/Add"):
            prefixes.append(n.name[: -len("/in_proj/Add")])

    fused = 0
    insert_before = {}
    new_inits = []
    for idx, p in enumerate(prefixes):
        in_proj_out = p + "/in_proj/Add_output_0"
        out_sub2 = by_name[p + "/out_proj/Sub_2"]
        out_name = out_sub2.output[0]
        wh_node = by_name[p + "/Where"]
        cast_mask = by_name.get(p + "/Cast")
        if cast_mask:
            exp_node = by_name.get(p + "/Expand")
            # /Where reads Cast_output_0 -> Expand(Unsqueeze_15, Shape_1)
            mask_name = exp_node.input[0]
        else:
            raise RuntimeError(f"Missing Cast/Expand in {p}")

        # Find depthwise_conv If + chunkwise_conv + causal_conv inside p
        if_node = by_name[p + "/depthwise_conv/If"]
        eb = [a.g for a in if_node.attribute if a.name == "else_branch"][0]
        concats = [sn for sn in eb.node if sn.op_type == "Concat"]
        # First concat merges [192, T-K]; second concat merges [left_scale, zeros]; third merges [zeros, right_scale]
        ls_name = concats[1].input[0]
        rs_name = concats[2].input[1]
        ls_arr = val(ls_name)
        rs_arr = val(rs_name)
        if ls_arr is None or rs_arr is None:
            raise RuntimeError(f"Missing scale arrays in {p}: {ls_name}, {rs_name}")

        # Find chunkwise & causal conv weights
        cw_node = None
        ca_node = None
        for n in g.node:
            if n.op_type == "Conv" and n.name.startswith(p + "/depthwise_conv/"):
                w = inits[n.input[1]]
                if w.shape[2] in (31, 15):
                    cw_node = n
                elif w.shape[2] in (16, 8):
                    ca_node = n
        if cw_node is None or ca_node is None:
            raise RuntimeError(f"Missing depthwise convs in {p}")

        cw_w = inits[cw_node.input[1]][:, 0, :]  # [C, K_chunk]
        cw_b = inits[cw_node.input[2]]           # [C]
        ca_w = inits[ca_node.input[1]][:, 0, :]  # [C, K_causal]
        ca_b = inits[ca_node.input[2]]           # [C]

        k_chunk = cw_w.shape[1]
        k_causal = ca_w.shape[1]

        # Extract out_proj swoosh constants
        shift = float(val(p + "/out_proj/Constant_output_0"))
        slope = float(val(p + "/out_proj/Constant_3_output_0"))
        bias = float(val(p + "/out_proj/Constant_4_output_0"))

        # Transpose [C, K] -> [K, C] contiguous float32!
        cw_wt = np.ascontiguousarray(cw_w.T, dtype=np.float32)
        ca_wt = np.ascontiguousarray(ca_w.T, dtype=np.float32)
        ls_t = np.ascontiguousarray(ls_arr.T, dtype=np.float32)
        rs_t = np.ascontiguousarray(rs_arr.T, dtype=np.float32)

        tag = f"sgl_cc_{idx}"
        n_cww = numpy_helper.from_array(cw_wt, name=f"{tag}_cww")
        n_cwb = numpy_helper.from_array(np.ascontiguousarray(cw_b, dtype=np.float32), name=f"{tag}_cwb")
        n_caw = numpy_helper.from_array(ca_wt, name=f"{tag}_caw")
        n_cab = numpy_helper.from_array(np.ascontiguousarray(ca_b, dtype=np.float32), name=f"{tag}_cab")
        n_ls = numpy_helper.from_array(ls_t, name=f"{tag}_ls")
        n_rs = numpy_helper.from_array(rs_t, name=f"{tag}_rs")
        new_inits.extend([n_cww, n_cwb, n_caw, n_cab, n_ls, n_rs])

        custom = helper.make_node(
            "ZipformerConvCore",
            inputs=[in_proj_out, mask_name, n_cww.name, n_cwb.name, n_caw.name, n_cab.name, n_ls.name, n_rs.name],
            outputs=[out_name],
            name=p + "/ZipformerConvCore",
            domain="com.sglang",
            k_chunk=int(k_chunk),
            k_causal=int(k_causal),
            shift=shift,
            slope=slope,
            bias=bias,
        )
        insert_before[id(out_sub2)] = custom
        fused += 1

    new_nodes = []
    for n in g.node:
        if id(n) in insert_before:
            new_nodes.append(insert_before[id(n)])
        else:
            new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(new_inits)
    return fused


def rewrite_relpos_softmax(m: onnx.ModelProto) -> int:
    g = m.graph
    by_name = {n.name: n for n in g.node}
    by_out = {o: n for n in g.node for o in n.output if o}
    saw_prefixes = [n.name[: -len("/Softmax")] for n in g.node if n.name.endswith("/self_attn_weights/Softmax")]
    replace_map = {}
    fused = 0
    for p in saw_prefixes:
        sm = by_name[p + "/Softmax"]
        qk = p + "/MatMul_output_0"
        qp = p + "/MatMul_1_output_0"
        wh = by_name.get(p + "/Where")
        if (p + "/MatMul") not in by_name or (p + "/MatMul_1") not in by_name or not wh:
            raise RuntimeError(f"Missing expected nodes in {p}")
        cast3 = by_out.get(wh.input[0])
        if not cast3 or cast3.op_type != "Cast":
            raise RuntimeError(f"Unexpected mask Cast in {p}")
        mask = cast3.input[0]
        custom = helper.make_node(
            "RelPosAttnSoftmax",
            inputs=[qk, qp, mask],
            outputs=[sm.output[0]],
            name=p + "/RelPosAttnSoftmax",
            domain="com.sglang",
        )
        replace_map[id(sm)] = custom
        fused += 1

    new_nodes = [replace_map.get(id(n), n) for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    return fused


def rewrite_self_attn_apply(m: onnx.ModelProto) -> int:
    g = m.graph
    by_name = {n.name: n for n in g.node}
    sa_prefixes = [n.name[: -len("/Reshape_1")] for n in g.node if n.name.endswith("/self_attn1/Reshape_1") or n.name.endswith("/self_attn2/Reshape_1")]
    replace_map = {}
    fused = 0
    for p in sa_prefixes:
        r1 = by_name[p + "/Reshape_1"]
        layer_pfx = p.rsplit("/", 1)[0]
        attn_name = layer_pfx + "/self_attn_weights/Softmax_output_0"
        val_name = p + "/in_proj/Add_output_0"
        custom = helper.make_node(
            "SelfAttnApply",
            inputs=[attn_name, val_name],
            outputs=[r1.output[0]],
            name=p + "/SelfAttnApply",
            domain="com.sglang",
        )
        replace_map[id(r1)] = custom
        fused += 1
    new_nodes = [replace_map.get(id(n), n) for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    return fused


def rewrite_nonlin_attn_apply(m: onnx.ModelProto) -> int:
    g = m.graph
    by_name = {n.name: n for n in g.node}
    nl_prefixes = [n.name[: -len("/Mul_4")] for n in g.node if n.name.endswith("/nonlin_attention/Mul_4")]
    replace_map = {}
    fused = 0
    for p in nl_prefixes:
        m4 = by_name[p + "/Mul_4"]
        layer_pfx = p.rsplit("/", 1)[0]
        attn_name = layer_pfx + "/self_attn_weights/Softmax_output_0"
        proj3_name = p + "/in_proj/Add_output_0"
        custom = helper.make_node(
            "NonlinAttnApply",
            inputs=[attn_name, proj3_name],
            outputs=[m4.output[0]],
            name=p + "/NonlinAttnApply",
            domain="com.sglang",
        )
        replace_map[id(m4)] = custom
        fused += 1
    new_nodes = [replace_map.get(id(n), n) for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    return fused


def rewrite_convnext_quant(m: onnx.ModelProto, fast_swoosh: bool = True) -> int:
    g = m.graph
    inits, consts = build_const_map(g)
    by_name = {n.name: n for n in g.node}

    def val(k):
        return inits.get(k, consts.get(k))

    reshape_out = by_name.get("/encoder_embed/Reshape")
    if not reshape_out:
        return 0
    x_in = "/encoder_embed/conv/9/Sub_3_output_0"
    dw_w = np.ascontiguousarray(np.transpose(inits["encoder_embed.convnext.depthwise_conv.weight"][:, 0], (1, 2, 0)), dtype=np.float32)
    dw_b = np.ascontiguousarray(inits["encoder_embed.convnext.depthwise_conv.bias"], dtype=np.float32)
    pw1_w = inits["encoder_embed.convnext.pointwise_conv1.weight"].reshape(384, 128).T  # [128, 384]
    pw1_b = np.ascontiguousarray(inits["encoder_embed.convnext.pointwise_conv1.bias"], dtype=np.float32)
    pw2_w = inits["encoder_embed.convnext.pointwise_conv2.weight"].reshape(128, 384).T  # [384, 128]
    pw2_b = np.ascontiguousarray(inits["encoder_embed.convnext.pointwise_conv2.bias"], dtype=np.float32)

    def sym_int8(w_f32):
        # Symmetric per-column int8 quantization
        sc = np.max(np.abs(w_f32), axis=0) / 127.0
        sc = np.where(sc == 0, 1.0, sc).astype(np.float32)
        q = np.clip(np.round(w_f32 / sc[None, :]), -127, 127).astype(np.int8)
        zp = np.array(0, dtype=np.int8)
        return np.ascontiguousarray(q), np.ascontiguousarray(sc), zp

    q1, s1, z1 = sym_int8(pw1_w)
    q2, s2, z2 = sym_int8(pw2_w)
    shift = float(val("/encoder_embed/convnext/activation/Constant_output_0"))
    slope = float(val("/encoder_embed/convnext/activation/Constant_4_output_0"))
    bias = float(val("/encoder_embed/convnext/activation/Constant_5_output_0"))

    new_inits = [
        numpy_helper.from_array(dw_w, name="sgl_cnq_dww"),
        numpy_helper.from_array(dw_b, name="sgl_cnq_dwb"),
        numpy_helper.from_array(q1, name="sgl_cnq_pw1_q"),
        numpy_helper.from_array(s1, name="sgl_cnq_pw1_s"),
        numpy_helper.from_array(z1, name="sgl_cnq_pw1_z"),
        numpy_helper.from_array(pw1_b, name="sgl_cnq_pw1_b"),
        numpy_helper.from_array(q2, name="sgl_cnq_pw2_q"),
        numpy_helper.from_array(s2, name="sgl_cnq_pw2_s"),
        numpy_helper.from_array(z2, name="sgl_cnq_pw2_z"),
        numpy_helper.from_array(pw2_b, name="sgl_cnq_pw2_b"),
    ]
    sw_op = "SwooshFast" if fast_swoosh else "Swoosh"
    seq_nodes = [
        helper.make_node("ConvNeXtPreDw7x7", [x_in, "sgl_cnq_dww", "sgl_cnq_dwb"], ["sgl_cnq_dw"], name="/encoder_embed/cn_predw", domain="com.sglang"),
        helper.make_node("DynamicQuantizeLinear", ["sgl_cnq_dw"], ["sgl_cnq_dw_q", "sgl_cnq_dw_s", "sgl_cnq_dw_z"], name="/encoder_embed/cn_dq1"),
        helper.make_node("MatMulInteger", ["sgl_cnq_dw_q", "sgl_cnq_pw1_q", "sgl_cnq_dw_z", "sgl_cnq_pw1_z"], ["sgl_cnq_m1_i32"], name="/encoder_embed/cn_mm1"),
        helper.make_node("Cast", ["sgl_cnq_m1_i32"], ["sgl_cnq_m1_f"], name="/encoder_embed/cn_cast1", to=1),
        helper.make_node("Mul", ["sgl_cnq_dw_s", "sgl_cnq_pw1_s"], ["sgl_cnq_sc1"], name="/encoder_embed/cn_smul1"),
        helper.make_node("Mul", ["sgl_cnq_m1_f", "sgl_cnq_sc1"], ["sgl_cnq_m1"], name="/encoder_embed/cn_mul1"),
        helper.make_node("Add", ["sgl_cnq_m1", "sgl_cnq_pw1_b"], ["sgl_cnq_h1"], name="/encoder_embed/cn_add1"),
        helper.make_node(sw_op, ["sgl_cnq_h1"], ["sgl_cnq_act"], name="/encoder_embed/cn_swoosh", domain="com.sglang", shift=shift, slope=slope, bias=bias),
        helper.make_node("DynamicQuantizeLinear", ["sgl_cnq_act"], ["sgl_cnq_act_q", "sgl_cnq_act_s", "sgl_cnq_act_z"], name="/encoder_embed/cn_dq2"),
        helper.make_node("MatMulInteger", ["sgl_cnq_act_q", "sgl_cnq_pw2_q", "sgl_cnq_act_z", "sgl_cnq_pw2_z"], ["sgl_cnq_m2_i32"], name="/encoder_embed/cn_mm2"),
        helper.make_node("Cast", ["sgl_cnq_m2_i32"], ["sgl_cnq_m2_f"], name="/encoder_embed/cn_cast2", to=1),
        helper.make_node("Mul", ["sgl_cnq_act_s", "sgl_cnq_pw2_s"], ["sgl_cnq_sc2"], name="/encoder_embed/cn_smul2"),
        helper.make_node("Mul", ["sgl_cnq_m2_f", "sgl_cnq_sc2"], ["sgl_cnq_m2"], name="/encoder_embed/cn_mul2"),
        helper.make_node("Add", ["sgl_cnq_m2", "sgl_cnq_pw2_b"], ["sgl_cnq_pw2"], name="/encoder_embed/cn_add2"),
        helper.make_node("ConvNeXtPostPermuteOut", [x_in, "sgl_cnq_pw2"], [reshape_out.output[0]], name="/encoder_embed/cn_postout", domain="com.sglang"),
    ]
    new_nodes = []
    for n in g.node:
        if id(n) == id(reshape_out):
            new_nodes.extend(seq_nodes)
        else:
            new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(new_inits)
    return 1


def rewrite_convnext(m: onnx.ModelProto) -> int:
    g = m.graph
    inits, consts = build_const_map(g)
    by_name = {n.name: n for n in g.node}

    def val(k):
        return inits.get(k, consts.get(k))

    reshape_out = by_name.get("/encoder_embed/Reshape")
    if not reshape_out:
        return 0
    x_in = "/encoder_embed/conv/9/Sub_3_output_0"
    dw_w = np.ascontiguousarray(np.transpose(inits["encoder_embed.convnext.depthwise_conv.weight"][:, 0], (1, 2, 0)), dtype=np.float32)  # [7,7,128]
    dw_b = np.ascontiguousarray(inits["encoder_embed.convnext.depthwise_conv.bias"], dtype=np.float32)
    pw1_w = np.ascontiguousarray(inits["encoder_embed.convnext.pointwise_conv1.weight"].reshape(384, 128), dtype=np.float32)
    pw1_b = np.ascontiguousarray(inits["encoder_embed.convnext.pointwise_conv1.bias"], dtype=np.float32)
    pw2_w = np.ascontiguousarray(inits["encoder_embed.convnext.pointwise_conv2.weight"].reshape(128, 384), dtype=np.float32)
    pw2_b = np.ascontiguousarray(inits["encoder_embed.convnext.pointwise_conv2.bias"], dtype=np.float32)

    shift = float(val("/encoder_embed/convnext/activation/Constant_output_0"))
    slope = float(val("/encoder_embed/convnext/activation/Constant_4_output_0"))
    bias = float(val("/encoder_embed/convnext/activation/Constant_5_output_0"))

    new_inits = [
        numpy_helper.from_array(dw_w, name="sgl_cn_dww"),
        numpy_helper.from_array(dw_b, name="sgl_cn_dwb"),
        numpy_helper.from_array(pw1_w, name="sgl_cn_pw1w"),
        numpy_helper.from_array(pw1_b, name="sgl_cn_pw1b"),
        numpy_helper.from_array(pw2_w, name="sgl_cn_pw2w"),
        numpy_helper.from_array(pw2_b, name="sgl_cn_pw2b"),
    ]
    custom = helper.make_node(
        "ConvNeXt2dOut",
        inputs=[x_in] + [x.name for x in new_inits],
        outputs=[reshape_out.output[0]],
        name="/encoder_embed/ConvNeXt2dOut",
        domain="com.sglang",
        shift=shift,
        slope=slope,
        bias=bias,
    )
    new_nodes = [custom if id(n) == id(reshape_out) else n for n in g.node]
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(new_inits)
    return 1


def rewrite_swoosh(m: onnx.ModelProto, op_type: str) -> tuple[int, int]:
    g = m.graph
    inits, consts = build_const_map(g)
    const_vals = {k: float(v.reshape(-1)[0]) for k, v in {**inits, **consts}.items() if v.size <= 2}

    by_out = {o: n for n in g.node for o in n.output}
    by_in = {}
    for n in g.node:
        for i in n.input:
            by_in.setdefault(i, []).append(n)

    remove_ids = set()
    replacements = {}
    fused_a = 0
    fused_b = 0

    for n in g.node:
        if n.op_type != "Log":
            continue
        add1 = by_out.get(n.input[0])
        if not add1 or add1.op_type != "Add":
            continue
        exp_n = next((by_out.get(inp) for inp in add1.input if by_out.get(inp) and by_out[inp].op_type == "Exp"), None)
        if not exp_n:
            continue
        src_exp = by_out.get(exp_n.input[0])

        if src_exp and src_exp.op_type == "Sub":
            x_name = src_exp.input[0]
            shift = const_vals.get(src_exp.input[1])
            c_cast = by_in.get(n.output[0], [None])[0]
            if not c_cast or c_cast.op_type != "Cast": continue
            eqs = [c for c in by_in.get(c_cast.output[0], []) if c.op_type == "Equal"]
            if not eqs: continue
            c_eq = eqs[0]
            whs = by_in.get(c_eq.output[0], [])
            if not whs or whs[0].op_type != "Where": continue
            c_wh = whs[0]
            s1s = by_in.get(c_wh.output[0], [])
            if not s1s or s1s[0].op_type != "Sub": continue
            c_s1 = s1s[0]
            c_mul = by_out.get(c_s1.input[1])
            if not c_mul or c_mul.op_type != "Mul": continue
            slope = const_vals.get(c_mul.input[1])
            s2s = by_in.get(c_s1.output[0], [])
            if not s2s or s2s[0].op_type != "Sub": continue
            c_s2 = s2s[0]
            bias = const_vals.get(c_s2.input[1])
            if shift is None or slope is None or bias is None: continue
            for rn in [src_exp, c_mul, exp_n, add1, n, c_cast, c_eq, c_wh, c_s1]:
                remove_ids.add(id(rn))
            replacements[id(c_s2)] = helper.make_node(
                op_type, inputs=[x_name], outputs=[c_s2.output[0]],
                name=n.name + "_fused", domain="com.sglang",
                shift=float(shift), slope=float(slope), bias=float(bias),
            )
            fused_a += 1

        elif src_exp and src_exp.op_type == "Neg":
            abs_n = by_out.get(src_exp.input[0])
            sub1 = by_out.get(abs_n.input[0]) if abs_n else None
            sub0 = by_out.get(sub1.input[1]) if sub1 and len(sub1.input) > 1 else None
            if not (abs_n and sub1 and sub0 and sub0.op_type == "Sub"): continue
            x_name = sub0.input[0]
            shift = const_vals.get(sub0.input[1])
            maxs = [c for c in by_in.get(sub0.output[0], []) if c.op_type == "Max"]
            adds_after_log = by_in.get(n.output[0], [])
            add_out = adds_after_log[0] if adds_after_log and adds_after_log[0].op_type == "Add" else None
            sub2s = by_in.get(add_out.output[0], []) if add_out else []
            sub2 = sub2s[0] if sub2s and sub2s[0].op_type == "Sub" else None
            sub3s = by_in.get(sub2.output[0], []) if sub2 else []
            sub3 = sub3s[0] if sub3s and sub3s[0].op_type == "Sub" else None
            mul_n = by_out.get(sub2.input[1]) if sub2 else None
            if not (maxs and add_out and sub2 and sub3 and mul_n and mul_n.op_type == "Mul"): continue
            slope = const_vals.get(mul_n.input[1]) or const_vals.get(mul_n.input[0])
            bias = const_vals.get(sub3.input[1])
            if shift is None or slope is None or bias is None: continue
            for rn in [sub0, mul_n, maxs[0], sub1, abs_n, src_exp, exp_n, add1, n, add_out, sub2]:
                remove_ids.add(id(rn))
            replacements[id(sub3)] = helper.make_node(
                op_type, inputs=[x_name], outputs=[sub3.output[0]],
                name=n.name + "_fused", domain="com.sglang",
                shift=float(shift), slope=float(slope), bias=float(bias),
            )
            fused_b += 1

    new_nodes = []
    for node in g.node:
        nid = id(node)
        if nid in remove_ids:
            continue
        new_nodes.append(replacements.get(nid, node))
    del g.node[:]
    g.node.extend(new_nodes)
    return fused_a, fused_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT_V2)
    ap.add_argument("--no-conv-core", action="store_true")
    ap.add_argument("--no-relpos", action="store_true")
    ap.add_argument("--no-convnext", action="store_true")
    ap.add_argument("--quant-convnext", action="store_true")
    ap.add_argument("--no-attn-apply", action="store_true")
    ap.add_argument("--no-swoosh", action="store_true")
    ap.add_argument("--exact-swoosh", action="store_true")
    args = ap.parse_args()

    m = onnx.load(str(args.src))
    orig_nodes = len(m.graph.node)
    orig_inits = len(m.graph.initializer)

    cc = 0 if args.no_conv_core else rewrite_conv_core(m, fast_simd=not args.exact_swoosh)
    rp = 0 if args.no_relpos else rewrite_relpos_softmax(m)
    sa_app = nl_app = 0
    if not args.no_attn_apply:
        sa_app = rewrite_self_attn_apply(m)
        nl_app = rewrite_nonlin_attn_apply(m)
    cn = 0
    if not args.no_convnext:
        if args.quant_convnext:
            cn = rewrite_convnext_quant(m, fast_swoosh=not args.exact_swoosh)
        else:
            cn = rewrite_convnext(m)
    sa = sb = 0
    if not args.no_swoosh:
        sa, sb = rewrite_swoosh(m, "Swoosh" if args.exact_swoosh else "SwooshFast")

    rm_n, rm_i = prune_dead(m.graph)
    if not any(o.domain == "com.sglang" for o in m.opset_import):
        opset = m.opset_import.add()
        opset.domain = "com.sglang"
        opset.version = 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(args.out))
    print(
        f"Saved {args.out.name}: ConvCore={cc} RelPos={rp} SelfAttn={sa_app} Nonlin={nl_app} ConvNeXt={cn}({'q' if args.quant_convnext else 'fp32'}) SwooshA={sa} SwooshB={sb} | "
        f"nodes: {orig_nodes}->{len(m.graph.node)} (-{rm_n} dead) | inits: {orig_inits}->{len(m.graph.initializer)} (-{rm_i} dead)"
    )


if __name__ == "__main__":
    main()
