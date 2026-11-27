# export_onnx.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# 重新定义与训练时完全相同的模型结构（或者直接导入训练脚本中的 Net 类）
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool  = nn.MaxPool2d(2)
        self.fc1   = nn.Linear(64 * 7 * 7, 128)
        self.fc2   = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# 1. 加载训练好的权重
model = Net()
model.load_state_dict(torch.load('mnist_cnn.pth', map_location='cpu'))
model.eval()   # 导出前务必切换到 eval 模式（Dropout/BatchNorm 行为会不同）

# 2. 创建示例输入（MNIST 为 1x28x28）
dummy_input = torch.randn(1, 1, 28, 28)

# 3. 导出为 ONNX
torch.onnx.export(
    model,
    dummy_input,
    "mnist_cnn.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=18,          # 建议使用 14 或更高
    do_constant_folding=True,
    verbose=False,
    external_data=False,
)

print("✅ ONNX model saved as mnist_cnn.onnx")