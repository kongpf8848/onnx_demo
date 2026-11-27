import os
from torchvision import datasets

# 1. 设置保存的根目录
output_dir = "mnist_images"
os.makedirs(output_dir, exist_ok=True)

# 2. 加载之前下载好的本地数据集
train_dataset = datasets.MNIST(root='./data', train=True, download=False)
test_dataset = datasets.MNIST(root='./data', train=False, download=False)


# 3. 定义保存函数
def save_dataset(dataset, subset_name):
    print(f"开始提取 {subset_name} 数据集，共 {len(dataset)} 张图片...")

    for i in range(len(dataset)):
        image, label = dataset[i]

        # 按标签创建子文件夹，例如 mnist_images/train/8
        label_dir = os.path.join(output_dir, subset_name, str(label))
        os.makedirs(label_dir, exist_ok=True)

        # 拼接文件名，例如 mnist_images/train/8/img_00042.png
        file_path = os.path.join(label_dir, f"img_{i:05d}.png")

        # 保存为 PNG 图片
        image.save(file_path)

    print(f"{subset_name} 数据集提取完成！\n")


# 4. 执行提取
save_dataset(train_dataset, "train")
save_dataset(test_dataset, "test")

print(f"🎉 所有图片已保存至 '{output_dir}' 文件夹！")