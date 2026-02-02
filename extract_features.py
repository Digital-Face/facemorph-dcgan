# 迭代法提取捏脸参数
import argparse
import os
import shutil
import time
import cv2
import dlib
import torchvision.transforms as transforms
import torch
import torch.nn as nn
import torch.nn.parallel
import torchvision
from PIL import Image
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import numpy as np
from datetime import datetime
from sklearn.decomposition import PCA
from model.finalLoss import calculateTotalLoss, generateImitatorImage


device = (
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

# 初始化模型和检测器
predictor_model = 'shape_predictor_68_face_landmarks.dat'
face_detector = dlib.get_frontal_face_detector()
face_shape_predictor = dlib.shape_predictor(predictor_model)

# 加载平均脸参数
def load_average_face_parameters(filepath):
    params = np.loadtxt(filepath, delimiter=",")
    return params

# 初始化面部参数
def initialize_face_parameters(average_params, param_count):
    face_params = average_params[:param_count].reshape(1, -1)
    face_params = torch.from_numpy(face_params).float().to(device).reshape(1, param_count, 1, 1)
    face_params.requires_grad = True  # 确保 requires_grad 为 True
    return face_params


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
    transforms.ToTensor()
])

# 处理图像并优化面部参数
def optimize_face_parameters(image_path, average_face_path, num_iterations=80, learning_rate=0.001, padding=0.6):
    input_photo = cv2.imread(image_path)
    if input_photo is None:
        print(f"Error reading image: {image_path}")
        return

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error reading image in grayscale: {image_path}")
        return

    detections = face_detector(img, 1)
    if len(detections) == 0:
        print('No face detected in the image')
        return

    detection = detections[0]
    shape = face_shape_predictor(img, detection)
    image = dlib.get_face_chip(input_photo, shape, size=512, padding=padding)
    align_img_path = './align.jpg'
    cv2.imwrite(align_img_path, image)
    input_img = Image.open(align_img_path)

    if input_img.mode != 'RGB':
        input_img = input_img.convert('RGB')
    input_img = transform(input_img)
    input_img_tensor = torch.unsqueeze(input_img.to(device), dim=0)
    print('input_img_tensor shape', input_img_tensor.shape)

    average_face_params = load_average_face_parameters(average_face_path)
    param_count = len(average_face_params)

    x = initialize_face_parameters(average_face_params, param_count)
    optimizer = optim.Adam([x], lr=learning_rate)
    scheduler_lr = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    for i in range(num_iterations):
        print(f"Before iteration {i + 1}, x: {x}")

        loss = calculateTotalLoss(x, input_img_tensor)
        optimizer.zero_grad()
        loss.backward(retain_graph=True)

        # 打印梯度值和损失值
        if x.grad is None:
            print("Gradients are None.")
        else:
            print(f"Iteration {i + 1}, Loss: {loss.item()}")
            print(f"Gradients: {x.grad}")
            print(f"x before step: {x}")

        optimizer.step()
        scheduler_lr.step()

        # 打印更新后的 x 值
        print(f"x after step: {x}")
        print(f"After iteration {i + 1}, x: {x}")

        if i % 50 == 0 or i == num_iterations - 1:
            intermediate_img_path = f'./intermediate_{i + 1}.png'
            generateImitatorImage(x, intermediate_img_path)

    x = x.clamp(0.0, 1.0)
    generateImitatorImage(x, num_iterations)


# 主函数
def main():
    input_photo_path = 'input_image/134cf27adf81633a222f41956fa0dfc.png'
    average_face_path = './AverageFace.txt'

    if not os.path.exists(input_photo_path):
        print(f"File not found: {input_photo_path}")
        return

    optimize_face_parameters(input_photo_path, average_face_path)

if __name__ == "__main__":
    main()