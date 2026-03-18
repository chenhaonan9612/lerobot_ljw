import onnx

# 加载模型
print("[1/3] 加载模型 ...")
model = onnx.load("deploy/trt_engines/pi05_model.onnx")

# 统计 LayerNorm 节点
ln_count = sum(1 for n in model.graph.node if n.op_type == "LayerNormalization")
print(f"  发现 {ln_count} 个 LayerNormalization 节点")

# 降 opset 到 14，自动拆解 LayerNormalization
print("[2/3] convert_version -> opset 14 ...")
model = onnx.version_converter.convert_version(model, 14)

# 验证剩余 LayerNorm 节点
remaining = sum(1 for n in model.graph.node if n.op_type == "LayerNormalization")
print(f"  剩余 LayerNorm 节点: {remaining}")

# 保存
out_path = "deploy/trt_engines/pi05_model_opset14.onnx"
print(f"[3/3] 保存: {out_path}")
onnx.save(model, out_path)
print("转换成功!")
