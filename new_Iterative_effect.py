# 迭代法提取捏脸参数
import argparse
import os
import shutil
import time
import cv2
import dlib

import torch
import torch.nn as nn
import torch.nn.parallel

from PIL import Image
import numpy as np
from datetime import datetime
from model.finalLoss import calculateFinalLoss, generateImitatorImage

default_input = './zjl.jpg'
parser = argparse.ArgumentParser(description='PyTorch Character Parameters Feature Extracting')
parser.add_argument('--input_path', '-i', default=default_input, type=str, metavar='PATH',
                    help='input photo path for face images')

predictor_model = 'shape_predictor_68_face_landmarks.dat'
face_detector = dlib.get_frontal_face_detector()
face_shape_predictor = dlib.shape_predictor(predictor_model)


def main():
    global args
    args = parser.parse_args()

    # 超参数
    ngpu = 1

    # Decide which device we want to run on
    device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")

    # 输入参照的照片
    input_photo_path = args.input_path
    input_photo = cv2.imread(input_photo_path)
    img = cv2.imread(input_photo_path, cv2.IMREAD_GRAYSCALE)

    # 读取照片并做人脸对齐以及裁切
    detections = face_detector(img, 1)  # dlib.mmod_rectangles

    # 检测人脸数量
    if len(detections) == 0:
        print('Please choose a photo with human face')
        return

    # step 3. fetch one of all face detections, and if it's mmod_rectangle , convert to rectabgle
    detection = detections[0]  # dlib.mmod_rectangle
    # the mmod_rectangle contains two parts : confidence and rect

    # step 4. get one face shape and return a single object name full_object_detection
    shape = face_shape_predictor(img, detection)  # dlib.full_object_detection

    # step 5. get one aligned face
    image = dlib.get_face_chip(input_photo, shape, size=512)  # numpy.ndarray
    cv2.imwrite(os.path.dirname(__file__) + os.sep + 'align.jpg', image)

    # 梯度下降法迭代获取最优解
    # 学习率，每 5 iterations 需要衰减 20%
    learning_rate = 1.0
    # 参照照片输入
    input_img = Image.open(os.path.dirname(__file__) + os.sep + 'align.jpg')

    # 初始化输入的捏脸参数
    x = torch.from_numpy(np.loadtxt('./AverageFace.txt', delimiter=","))
    x = torch.reshape(x, (1, len(x), 1, 1)).float().to(device)

    optimizer = torch.optim.SGD([x.requires_grad_()], lr=learning_rate, momentum=0.9)

    # 迭代学习率
    scheduler_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.8)  # 设置学习率下降策略

    # 通过50次迭代找到最优解
    for i in range(50):
        # 计算loss，并通过中心差分法计算梯度
        loss = calculateFinalLoss(x, input_img)

        optimizer.zero_grad()
        loss.backward(retain_graph=True)
        optimizer.step()
        scheduler_lr.step()
        print(loss.item())

    x = x.clamp(0.0, 1.0)
    print(x)
    generateImitatorImage(x)


if __name__ == "__main__":
    main()
