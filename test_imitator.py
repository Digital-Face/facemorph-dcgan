from model.imitator import imitator
import torch
from utils.FaceMorphDataset import FaceMorphDataReader
import torchvision
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import torchvision.utils as vutils
import numpy as np
from PIL import Image,ImageFilter
from torchvision.transforms import Compose, ToTensor, ToPILImage


# def main():
#     # Number of GPUs available. Use 0 for CPU mode.
#     ngpu = 1
#
#     # Decide which device we want to run on
#     device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
#
#     # 加载预训练模型
#     # G = torch.load("./imitator.pth")
#     G_1000 = torch.load("./imitator_epoch_500.pth")
#
#     # 加载数据
#     root_dir = "./data/engine/male"
#
#     test_data = FaceMorphDataReader(root_dir, False, torchvision.transforms.Compose([
#                                                                 torchvision.transforms.ToTensor()]))
#     test_dataloader = DataLoader(test_data, batch_size=1, shuffle=True, num_workers=2)
#     print(len(test_dataloader))
#
#     for n, [params, real_img] in enumerate(test_dataloader, 0):
#         params = params.to(device)
#         real_img = real_img.to(device)
#
#         # fake_img = G(params)
#         fake_img_1000 = G_1000(params)
#
#         # 绘制生成图像
#         ToPILImage = torchvision.transforms.ToPILImage()
#         # fake_img = ToPILImage(fake_img[0])
#         fake_img_1000 = ToPILImage(fake_img_1000[0])
#         real_img = ToPILImage(real_img[0])
#         # fake_img.save("fake.png")
#         real_img.save("1237wsqdejuhsd.png")
#         fake_img_1000.save("fake_500.png")
#         break
#
#
# if __name__ == "__main__":
#     main()
from torch.utils.data import Dataset, DataLoader
import cv2
import os


class FaceMorphDataReader(Dataset):
    def __init__(self, root_dir: str, is_train: bool, transform):
        self.root_dir = root_dir
        self.is_train = is_train
        self.data_path = os.path.join(self.root_dir, "train" if self.is_train else "test")
        self.input_paths = os.listdir(os.path.join(self.data_path, "inputs"))
        self.img_paths = os.listdir(os.path.join(self.data_path, "images"))
        self.transform = transform
        if len(self.input_paths) != len(self.img_paths):
            raise Exception(
                "输入{}数据 : {}与图像数量 : {}不匹配！请检查数据内容！".format(self.root_dir, len(self.input_paths),
                                                                              len(self.img_paths)))

    def __getitem__(self, item):
        img = Image.open(os.path.join(self.data_path, "images", self.img_paths[item]))
        img = img.convert('RGB')
        img = self.transform(img)
        facemorph_params_path = self.input_paths[item]
        facemorph_params = torch.from_numpy(
            np.loadtxt(os.path.join(self.data_path, "inputs", facemorph_params_path), delimiter=","))
        facemorph_params = torch.reshape(facemorph_params, (len(facemorph_params), 1, 1)).float()
        return facemorph_params, img

    def __len__(self):
        return len(self.input_paths)


def load_manual_input(image_path, params_path, transform):
    img = Image.open(image_path)
    img = img.convert('RGB')
    img = transform(img)

    facemorph_params = torch.from_numpy(np.loadtxt(params_path, delimiter=","))
    facemorph_params = torch.reshape(facemorph_params, (len(facemorph_params), 1, 1)).float()

    img = img.unsqueeze(0)
    facemorph_params = facemorph_params.unsqueeze(0)

    return facemorph_params, img


def denoise_image(image_path, output_path):
    image = cv2.imread(image_path)
    denoised_image = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    cv2.imwrite(output_path, denoised_image)


def postprocess_image(image):
    # 中值滤波
    image = image.filter(ImageFilter.MedianFilter(size=3))
    # 锐化滤波
    image = image.filter(ImageFilter.SHARPEN)
    return image







def main():
    ngpu = 1
    device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
    G_1000 = torch.load("imitator_models/imitator_epoch_500.pth")

    image_path = "./1717301983.png"
    params_path = "./1717301983.txt"

    denoise_image(image_path, "./denoised_image.png")

    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor()
    ])

    params, real_img = load_manual_input("./denoised_image.png", params_path, transform)
    params = params.to(device)
    real_img = real_img.to(device)

    fake_img_1000 = G_1000(params)

    ToPILImage = torchvision.transforms.ToPILImage()
    fake_img_1000 = ToPILImage(fake_img_1000[0])
    fake_img_1000 = postprocess_image(fake_img_1000)
    real_img = ToPILImage(real_img[0])

    real_img.save("manual_real_img.png")
    fake_img_1000.save("manual_fake_img_500.png")


if __name__ == "__main__":
    main()
