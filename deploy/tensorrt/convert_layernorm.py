"""
将 ONNX 模型中的 LayerNormalization (opset17) 拆解为基础算子，
使其兼容 TensorRT 8.5。

LayerNormalization 的数学等价拆解：
  mean = ReduceMean(input)
  diff = Sub(input, mean)
  diff_sq = Mul(diff, diff)
  var = ReduceMean(diff_sq)
  var_eps = Add(var, epsilon)
  std = Sqrt(var_eps)
  norm = Div(diff, std)
  output = Add(Mul(norm, weight), bias)

用法:
  python convert_layernorm.py --input pi05_model.onnx --output pi05_model_trt85.onnx --simplify
"""

import os
import argparse
import sys

import numpy as np
import onnx
from onnx import numpy_helper, helper


def fix_cumsum_input_types(model: onnx.ModelProto) -> onnx.ModelProto:
    """在 CumSum 节点前插入 Cast(to=int32)，修复 TRT 8.5 不支持 bool/int64 的问题"""
    from onnx import TensorProto

    graph = model.graph
    nodes_to_add = []
    fixed = 0

    # 收集已知的 tensor 类型信息
    # 从 graph inputs
    type_map = {}
    for inp in graph.input:
        if inp.type.tensor_type.elem_type:
            type_map[inp.name] = inp.type.tensor_type.elem_type
    # 从 graph outputs of Cast/other nodes (limited, but helpful)
    for init in graph.initializer:
        type_map[init.name] = init.data_type

    for node in graph.node:
        if node.op_type != "CumSum":
            continue

        data_input = node.input[0]
        input_type = type_map.get(data_input)

        # 如果输入是 bool(9) 或 int64(7)，插入 Cast 到 int32(6)
        needs_cast = False
        if input_type in (TensorProto.BOOL, TensorProto.INT64):
            needs_cast = True
        elif input_type is None:
            # 类型未知时，安全地插入 Cast（int32 -> int32 是无损的）
            needs_cast = True

        if needs_cast:
            prefix = node.name.replace("/", "_").replace(".", "_") or f"cumsum_{fixed}"
            cast_out = f"{prefix}_cast_to_int32"
            cast_node = helper.make_node(
                "Cast",
                inputs=[data_input],
                outputs=[cast_out],
                name=f"{prefix}_CastToInt32",
                to=TensorProto.INT32,
            )
            node.input[0] = cast_out
            nodes_to_add.append(cast_node)
            fixed += 1
            print(f"  [CumSum 修复] {node.name}: 插入 Cast -> int32")

    if nodes_to_add:
        # 将 Cast 节点插入到图的前面
        for n in reversed(nodes_to_add):
            graph.node.insert(0, n)

    return model, fixed


def decompose_layer_norm(model: onnx.ModelProto) -> onnx.ModelProto:
    """将所有 LayerNormalization 节点拆解为 TRT 8.5 支持的基础算子"""

    graph = model.graph
    nodes_to_remove = []
    nodes_to_add = []
    initializers_to_add = []

    for node in graph.node:
        if node.op_type != "LayerNormalization":
            continue

        print(f"  [拆解] {node.name}")

        # ---------- 解析属性 ----------
        axis = -1
        epsilon = 1e-5
        for attr in node.attribute:
            if attr.name == "axis":
                axis = attr.i
            elif attr.name == "epsilon":
                epsilon = attr.f

        inp = node.input[0]       # 输入张量
        weight = node.input[1]    # gamma (scale)
        bias = node.input[2] if len(node.input) > 2 else None  # beta (bias)
        output = node.output[0]   # 输出

        prefix = node.name.replace("/", "_").replace(".", "_")

        # ---------- epsilon 常量 ----------
        eps_name = f"{prefix}_epsilon"
        eps_tensor = numpy_helper.from_array(
            np.array(epsilon, dtype=np.float32), name=eps_name
        )
        initializers_to_add.append(eps_tensor)

        # ---------- axis 常量 (用于 ReduceMean) ----------
        axes_name = f"{prefix}_axes"
        axes_tensor = numpy_helper.from_array(
            np.array([axis], dtype=np.int64), name=axes_name
        )
        initializers_to_add.append(axes_tensor)

        # ---------- 构建子图节点 ----------
        # 1) mean = ReduceMean(input, axes, keepdims=1)
        mean_out = f"{prefix}_mean"
        mean_node = helper.make_node(
            "ReduceMean",
            inputs=[inp, axes_name],
            outputs=[mean_out],
            name=f"{prefix}_ReduceMean1",
            keepdims=1,
        )

        # 2) diff = Sub(input, mean)
        diff_out = f"{prefix}_diff"
        diff_node = helper.make_node(
            "Sub",
            inputs=[inp, mean_out],
            outputs=[diff_out],
            name=f"{prefix}_Sub",
        )

        # 3) diff_sq = Mul(diff, diff)
        diff_sq_out = f"{prefix}_diff_sq"
        diff_sq_node = helper.make_node(
            "Mul",
            inputs=[diff_out, diff_out],
            outputs=[diff_sq_out],
            name=f"{prefix}_Mul_sq",
        )

        # 4) var = ReduceMean(diff_sq, axes, keepdims=1)
        var_out = f"{prefix}_var"
        var_node = helper.make_node(
            "ReduceMean",
            inputs=[diff_sq_out, axes_name],
            outputs=[var_out],
            name=f"{prefix}_ReduceMean2",
            keepdims=1,
        )

        # 5) var_eps = Add(var, epsilon)
        var_eps_out = f"{prefix}_var_eps"
        var_eps_node = helper.make_node(
            "Add",
            inputs=[var_out, eps_name],
            outputs=[var_eps_out],
            name=f"{prefix}_Add_eps",
        )

        # 6) std = Sqrt(var_eps)
        std_out = f"{prefix}_std"
        std_node = helper.make_node(
            "Sqrt",
            inputs=[var_eps_out],
            outputs=[std_out],
            name=f"{prefix}_Sqrt",
        )

        # 7) norm = Div(diff, std)
        norm_out = f"{prefix}_norm"
        norm_node = helper.make_node(
            "Div",
            inputs=[diff_out, std_out],
            outputs=[norm_out],
            name=f"{prefix}_Div",
        )

        # 8) scaled = Mul(norm, weight)
        scaled_out = f"{prefix}_scaled"
        scaled_node = helper.make_node(
            "Mul",
            inputs=[norm_out, weight],
            outputs=[scaled_out],
            name=f"{prefix}_Mul_scale",
        )

        # 9) output = Add(scaled, bias) 或直接输出
        if bias:
            bias_node = helper.make_node(
                "Add",
                inputs=[scaled_out, bias],
                outputs=[output],
                name=f"{prefix}_Add_bias",
            )
            new_nodes = [
                mean_node, diff_node, diff_sq_node, var_node,
                var_eps_node, std_node, norm_node, scaled_node, bias_node,
            ]
        else:
            # 没有 bias，Mul 直接输出到 output
            scaled_node = helper.make_node(
                "Mul",
                inputs=[norm_out, weight],
                outputs=[output],
                name=f"{prefix}_Mul_scale",
            )
            new_nodes = [
                mean_node, diff_node, diff_sq_node, var_node,
                var_eps_node, std_node, norm_node, scaled_node,
            ]

        nodes_to_remove.append(node)
        nodes_to_add.extend(new_nodes)

    if not nodes_to_remove:
        print("  未找到 LayerNormalization 节点，无需转换。")
        return model

    # ---------- 替换节点 ----------
    for n in nodes_to_remove:
        graph.node.remove(n)
    graph.node.extend(nodes_to_add)

    # 添加新的 initializer
    graph.initializer.extend(initializers_to_add)

    # 降低 opset 版本到 16（避免其他 opset17 算子问题）
    for opset in model.opset_import:
        if opset.domain == "" or opset.domain == "ai.onnx":
            if opset.version > 16:
                print(f"  [opset] {opset.version} -> 16")
                opset.version = 16

    return model


def main():
    parser = argparse.ArgumentParser(
        description="拆解 ONNX 中的 LayerNormalization 以兼容 TensorRT 8.5"
    )
    parser.add_argument(
        "--input", "-i",
        default="deploy/trt_engines/pi05_model.onnx",
        help="输入 ONNX 文件路径",
    )
    parser.add_argument(
        "--output", "-o",
        default="deploy/trt_engines/pi05_model_trt85.onnx",
        help="输出 ONNX 文件路径",
    )
    parser.add_argument(
        "--simplify", "-s",
        action="store_true",
        help="是否使用 onnxsim 简化模型（推荐）",
    )
    args = parser.parse_args()

    # 1. 加载模型（含外部权重，~12GB，Orin 64GB 内存足够）
    print(f"[1/4] 加载模型: {args.input}")
    model_dir = os.path.dirname(os.path.abspath(args.input))
    model = onnx.load(args.input, load_external_data=False)
    onnx.load_external_data_for_model(model, model_dir)

    # 2. 统计 LayerNorm 节点数量
    ln_count = sum(1 for n in model.graph.node if n.op_type == "LayerNormalization")
    print(f"[2/4] 发现 {ln_count} 个 LayerNormalization 节点")

    if ln_count != 0:
        # 3. 拆解 LayerNorm
        print("[3/5] 拆解 LayerNormalization ...")
        model = decompose_layer_norm(model)

    # 4. 修复 CumSum 输入类型
    print("[4/5] 修复 CumSum 输入类型 (bool/int64 -> int32) ...")
    model, cumsum_fixed = fix_cumsum_input_types(model)
    print(f"  修复了 {cumsum_fixed} 个 CumSum 节点")

    # 5. (可选) onnxsim 简化
    if args.simplify:
        try:
            from onnxsim import simplify
            print("[3.5/4] 使用 onnxsim 简化模型 ...")
            model_sim, ok = simplify(model)
            if ok:
                model = model_sim
                print("  简化成功")
            else:
                print("  简化失败，使用未简化版本")
        except ImportError:
            print("  未安装 onnxsim，跳过简化 (pip install onnxsim)")

    # 6. 保存（使用外部数据模式，避免 protobuf 2GB 限制）
    print(f"[5/5] 保存: {args.output}")
    output_name = os.path.basename(args.output)
    onnx.save(
        model,
        args.output,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=output_name + ".data",
    )
    print(f"  已保存模型: {args.output}")
    print(f"  外部数据文件: {args.output}.data")

    # 统计结果
    remaining = sum(1 for n in model.graph.node if n.op_type == "LayerNormalization")
    print(f"\n{'='*50}")
    print(f"转换完成!")
    print(f"  原始 LayerNorm 节点: {ln_count}")
    print(f"  剩余 LayerNorm 节点: {remaining}")
    print(f"  输出文件: {args.output}")
    print(f"\n下一步，使用 trtexec 转换:")
    print(f"  /usr/src/tensorrt/bin/trtexec \\")
    print(f"    --onnx={args.output} \\")
    print(f"    --saveEngine=deploy/trt_engines_out/pi05_model.trt \\")
    print(f"    --fp16 --workspace=4096 --verbose")


if __name__ == "__main__":
    main()
