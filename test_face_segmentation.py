# # 测试面部分割模型效果
import math
import os
import torch
from torch import nn
from PIL import Image
import torchvision
import matplotlib.pyplot as plt
from torchvision.models.resnet import ResNet50_Weights
from utils.FaceSegmentationDataset import FaceSegmentationDataReader
from torch.utils.data import DataLoader
from model.face_segmentation import face_segmentation
import numpy as np

def main():
    ngpu = 1  # 指定gpu

    device = torch.device('cuda' if (torch.cuda.is_available() and ngpu > 0) else 'cpu')

    if os.path.exists('./Segmentation_model/model_epoch_100.pth'):
        # 加载模型的整个字典对象
        checkpoint = torch.load('./Segmentation_model/model_epoch_100.pth', map_location=device)

        # 将模型的state_dict提取出来
        model_state_dict = checkpoint['model_dict']

        # 初始化模型
        resnet = torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)
        F2_model = face_segmentation(resnet)

        # 加载提取的state_dict
        F2_model.load_state_dict(model_state_dict)

        F2_model.to(device)

        F2_model.eval()

        batch_size = 1
        workers = 2

        # 加载数据集
        dataset = FaceSegmentationDataReader(root_dir='./data/helen', is_train=False, resize=512)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers)

        toplimage = torchvision.transforms.ToPILImage()

        # 测试结果
        with torch.no_grad():
            for i, [semantic, img] in enumerate(dataloader):
                img = img.to(device)
                semantic = semantic.to(device)

                output = F2_model(img)  # 前向传播传入

                # 获取输出的softmax类别概率
                output_softmax = torch.softmax(output, dim=1)

                output_pred = torch.argmax(output_softmax, dim=1)

                # 选择需要的类别脸部五官
                facial_features = [1, 2, 3, 4, 5, 6, 7, 8, 9]

                # 创建一个Figure对象
                fig, axs = plt.subplots(2, 5, figsize=(15, 6))
                axs = axs.ravel()

                # 显示原始输入的图像
                axs[0].imshow(toplimage(img[0].cpu()))  # 从GPU转移到CPU并且转换为PIL图像
                axs[0].set_title('Orgin Input')

                # 将五官分割结果进行绘制
                for i, index in enumerate(facial_features):
                    # 生成当前类别的图像
                    img_mask = (output_pred == index).float()
                    # 显示当前生成的类别图像
                    axs[i + 1].imshow(img_mask.cpu().numpy()[0], cmap='gray')
                    axs[i + 1].set_title(f'class{index} Segmentation')

                # 将多余子图进行隐藏
                for j in range(len(facial_features) + 1, len(axs)):
                    axs[j].axis('off')

                # 调整子图间距
                plt.tight_layout()
                plt.show()

                break

if __name__ == '__main__':
    main()


#
# def main():
#     # Number of GPUs available. Use 0 for CPU mode.
#     ngpu = 1
#
#     # Decide which device we want to run on
#     device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
#
#     if os.path.exists('./face_segmantation_500.pth'):
#         # 加载模型
#         F2 = torch.load('./face_segmantation_500.pth')
#
#         batch_size = 1
#         workers = 2
#
#         # 加载数据集
#         datasets = FaceSegmentationDataReader(root_dir="./data/helencrop", is_train=False, resize=512)
#         dataloader = DataLoader(datasets, batch_size=batch_size, shuffle=True, num_workers=workers)
#
#         # 绘制生成图像
#         ToPILImage = torchvision.transforms.ToPILImage()
#
#         # 测试结果
#         with torch.no_grad():
#             for n, [semantic, img] in enumerate(dataloader):
#                 img = img.to(device)
#                 semantic = semantic.to(device)
#
#                 output = F2(img)
#
#                 # 创建一个Figure对象
#                 fig = plt.figure()
#
#                 # 定义子图的布局
#                 grid_spec = fig.add_gridspec(nrows=2, ncols=3)
#                 ax1 = fig.add_subplot(grid_spec[0])
#                 ax2 = fig.add_subplot(grid_spec[1])
#                 ax3 = fig.add_subplot(grid_spec[2])
#                 ax4 = fig.add_subplot(grid_spec[3])
#                 ax5 = fig.add_subplot(grid_spec[4])
#
#                 # 0 - 背景，1 - 脸部，2 - 右眉，3 - 左眉，4 - 右眼，5 - 左眼， 6 - 鼻子，7 - 上唇，8 - 唇中，9 - 下唇，10 - 头发
#                 index = 4
#                 # 在不同的子图上显示图片
#                 ax1.imshow(ToPILImage(img[0]))
#                 ax1.set_title('Orgin Input')
#                 ax2.imshow(semantic.cpu().numpy()[0, 1], cmap="gray")
#                 ax2.set_title('Orgin Segmentation')
#                 # 输出值有负值，需要去掉
#                 ax3.imshow(output.cpu().numpy()[0, 1], cmap="gray")
#                 ax3.set_title('Model Segmentation')
#
#                 ax4.imshow(semantic.cpu().numpy()[0, index], cmap="gray")
#                 ax4.set_title('Orgin Segmentation')
#                 # 输出值有负值，需要去掉
#                 ax5.imshow(output.cpu().numpy()[0, index], cmap="gray")
#                 ax5.set_title('Model Segmentation')
#
#                 # 调整子图之间的距离
#                 plt.tight_layout()
#                 plt.show()
#
#                 break
#
#
# if __name__ == "__main__":
#     main()

