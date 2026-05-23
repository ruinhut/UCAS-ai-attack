import torch
import torch.nn as nn
import numpy as np
import os
from torchvision.models import resnet50
import art
from art.estimators.classification import PyTorchClassifier
from art.utils import load_dataset

art.config.ART_DATA_PATH = './data'


def main():
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 使用 ART 加载 CIFAR-10 数据集
    print("正在使用 art.utils.load_dataset 加载数据集...")
    (x_train, y_train), (x_test, y_test), min_, max_ = load_dataset('cifar10')

    # 调整数据维度 (N, H, W, C) -> (N, C, H, W)
    x_test = np.transpose(x_test, (0, 3, 1, 2)).astype(np.float32)
    # y_test 是 one-hot 编码，转换为索引
    y_test_indices = np.argmax(y_test, axis=1)

    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    # 创建 ResNet-50 模型结构
    print("创建模型结构...")
    model = resnet50(weights=None)
    # 修改第一层卷积以适应32×32输入
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # 移除最大池化层
    model.maxpool = nn.Identity()
    # 修改全连接层以适应10个类别
    model.fc = nn.Linear(model.fc.in_features, 10)

    # 加载模型权重
    model_path = 'models/cifar10_resnet50_best.pth'
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        return

    print(f"加载模型权重: {model_path}")
    try:
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
    except Exception as e:
        print(f"加载模型失败: {e}")
        return

    # 定义损失函数和优化器 (ART Classifier 需要，即使仅用于推理)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 定义归一化参数 (与训练时一致)
    # 注意：ART 的 preprocessing 会自动处理广播，但为了安全起见，我们reshape成 (3, 1, 1)
    mean = np.array([0.4914, 0.4822, 0.4465]).reshape((3, 1, 1)).astype(np.float32)
    std = np.array([0.2023, 0.1994, 0.2010]).reshape((3, 1, 1)).astype(np.float32)

    # 使用 ART PyTorchClassifier 包装模型
    print("初始化 ART PyTorchClassifier...")
    classifier = PyTorchClassifier(
        model=model,
        loss=criterion,
        optimizer=optimizer,
        input_shape=(3, 32, 32),
        nb_classes=10,
        preprocessing=(mean, std),
        clip_values=(0.0, 1.0),
        device_type='gpu' if torch.cuda.is_available() else 'cpu'
    )

    # 1. 收集每个类别的前100张图片
    print("正在收集每个类别的前100张图片...")
    class_images = {i: [] for i in range(10)}
    class_targets = {i: [] for i in range(10)}
    counts = {i: 0 for i in range(10)}
    target_count = 100

    for i in range(len(x_test)):
        target = y_test_indices[i]
        if counts[target] < target_count:
            class_images[target].append(x_test[i])
            class_targets[target].append(target)
            counts[target] += 1

        if all(c >= target_count for c in counts.values()):
            break

    print("\n开始评估...")
    print("-" * 40)
    print(f"{'类别':<10} | {'准确率 (前100张)':<15}")
    print("-" * 40)

    total_correct = 0
    total_samples = 0

    for i in range(10):
        class_name = classes[i]
        imgs = np.array(class_images[i])
        targets = np.array(class_targets[i])

        if len(imgs) == 0:
            print(f"{class_name:<10} | N/A (无数据)")
            continue

        # 使用 ART classifier 进行推理
        # predict 返回的是 logits 或 probabilities (取决于模型输出)，这里是 logits
        predictions = classifier.predict(imgs)
        predicted_indices = np.argmax(predictions, axis=1)

        correct = np.sum(predicted_indices == targets)
        total = len(targets)
        acc = 100. * correct / total

        print(f"{class_name:<10} | {acc:.2f}% ({correct}/{total})")

        total_correct += correct
        total_samples += total

    print("-" * 40)
    if total_samples > 0:
        print(f"平均准确率 : {100. * total_correct / total_samples:.2f}%")

    # 2. 测试对抗样本
    test_adversarial(classifier)

def test_adversarial(classifier):
    print("\n" + "="*40)
    print("正在评估干净对抗样本 (data/x_subsetadv.npy)...")
    x_path = './data/x_subsetadv.npy'
    y_path = './data/y_subsetadv.npy'

    if not os.path.exists(x_path) or not os.path.exists(y_path):
        print(f"跳过: 找不到 {x_path} 或 {y_path}")
        return

    try:
        x_adv = np.load(x_path)
        y_adv = np.load(y_path)

        print(f"加载了 {len(x_adv)} 个样本")

        # x_adv 应该是 (N, 3, 32, 32) 且范围 [0, 1] (如果生成时是这样的话)
        # y_adv 应该是索引

        predictions = classifier.predict(x_adv)
        predicted_indices = np.argmax(predictions, axis=1)

        correct = np.sum(predicted_indices == y_adv)
        total = len(y_adv)

        print(f"对抗样本准确率: {100. * correct / total:.2f}% ({correct}/{total})")
        print("="*40)
    except Exception as e:
        print(f"评估干净对抗样本时出错: {e}")

if __name__ == '__main__':
    main()
