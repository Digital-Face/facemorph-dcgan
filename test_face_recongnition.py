# from model.face_recongnition import FacialEmbedding, DiscriminativeLoss
#
#
# def main():
#     w = 128
#     print(FacialEmbedding('./data/helen/train/imgs/232194_1.jpg', w, w).size())
#
#
# if __name__ == '__main__':
#     main()
from LightCNN.light_cnn import LightCNN_29Layers_v2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '')  # 去掉 "module." 前缀
        new_state_dict[new_key] = v
    return new_state_dict

# 加载模型
lightcnn = LightCNN_29Layers_v2()
try:
    checkpoint = torch.load('./LightCNN_29Layers_V2_checkpoint.pth', map_location=device)
    state_dict = checkpoint.get('state_dict', checkpoint)
    state_dict = remove_module_prefix(state_dict)
    lightcnn.load_state_dict(state_dict, strict=False)
    lightcnn = lightcnn.to(device).train()
    print("Model loaded successfully.")
except Exception as e:
    print(f"加载LightCNN模型时出错: {e}")

def preprocess_image(image_path):
    preprocess = transforms.Compose([
        transforms.Grayscale(),  # 转换为灰度图像
        transforms.Resize((128, 128)),  # 调整图像大小
        transforms.ToTensor(),  # 转换为Tensor
        transforms.Normalize(mean=[0.5], std=[0.5])  # 归一化
    ])

    image = Image.open(image_path)
    image = preprocess(image)
    image = image.unsqueeze(0)  # 添加批次维度，使其变为 [1, 1, 128, 128]
    return image.to(device)  # 移动图像到模型所在设备

def predict(image_path, model):
    image = preprocess_image(image_path)
    with torch.no_grad():
        output, features = model(image)
    _, predicted = torch.max(output, 1)
    return predicted.item(), features

def plot_features(features):
    # 提取的特征通常是二维的 (batch_size, feature_length)，对于单张图片，特征尺寸应为 (1, feature_length)
    features = features.cpu().numpy().squeeze()  # 从GPU转到CPU并去掉batch维度
    plt.figure(figsize=(15, 5))
    sns.heatmap(features.reshape(1, -1), cmap="viridis", cbar=True)
    plt.title('提取特征')
    plt.xlabel('特征指标')
    plt.show()

if __name__ == "__main__":
    image_path = "./input_image/ff9219992dae336bd2ffdb2455c14b3.png"  # 输入图像的路径

    # 进行预测
    prediction, features = predict(image_path, lightcnn)

    # 打印预测结果
    print(f"Predicted class: {prediction}")

    # 可视化提取的特征
    plot_features(features)
