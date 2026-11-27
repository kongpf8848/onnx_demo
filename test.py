
import torch
print("+++++++++ßjack")
print(torch.__version__)
print(torch.backends.mps.is_available())   # 应输出 True
print(torch.backends.mps.is_built())  # 应输出 True

import onnxruntime as ort
import numpy as np

# 加载模型
session = ort.InferenceSession("mnist_cnn.onnx")

# 查看模型实际的 opset 版本（应为 18）
print("Model opset:", session.get_modelmeta().custom_metadata_map.get("opset", "unknown"))

# 用随机输入测试
dummy_input = np.random.randn(1, 1, 28, 28).astype(np.float32)
outputs = session.run(None, {"input": dummy_input})

print("Inference successful.")
print("Output shape:", outputs[0].shape)   # 预期 (1, 10)