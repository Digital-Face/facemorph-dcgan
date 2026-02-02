import torchvision.models as models
from torchvision.models import VGG19_Weights
import torch.nn as nn
from PIL import Image
from torchvision import transforms
# 从torchvision中获取已经训练好的vgg19模型
# 使用.feature获取特征处理的卷积层部分，使用.eval选择评估模式
cnn = models.vgg19(weights=VGG19_Weights.DEFAULT).features.eval()
# print(cnn)


# 第一：使用卷积神经网络提取：
#       ‘内容图像’的内容、语义信息
#       ‘风格图像’的 纹理 颜色 等风格信息
# 第二：基于提取的特征信息，训练调整生成图像：
#       使其在内容上接近‘内容图像’，使其在风格上接近‘风格图像’
# 提取图片的风格与内容，使用VGG-19，前五层提取风格信息，conv1-conv5提取风格，conv4提取内容信息

# 打印结果
'''
Sequential(
  (0): Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (1): ReLU(inplace=True)
  (2): Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (3): ReLU(inplace=True)
  (4): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (5): Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (6): ReLU(inplace=True)
  (7): Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (8): ReLU(inplace=True)
  (9): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (10): Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (11): ReLU(inplace=True)
  (12): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (13): ReLU(inplace=True)
  (14): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (15): ReLU(inplace=True)
  (16): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (17): ReLU(inplace=True)
  (18): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (19): Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (20): ReLU(inplace=True)
  (21): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (22): ReLU(inplace=True)
  (23): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (24): ReLU(inplace=True)
  (25): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (26): ReLU(inplace=True)
  (27): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (28): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (29): ReLU(inplace=True)
  (30): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (31): ReLU(inplace=True)
  (32): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (33): ReLU(inplace=True)
  (34): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (35): ReLU(inplace=True)
  (36): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
)
'''
# 基于卷积层的位置，对这些层进行分别编号，专门使用其中的某些层
count = 0  # 表示卷积层的位置
model = nn.Sequential()  # 定义一个空模型
# 遍历cnn.chirdren重新命名模型中的每个层
for layer in cnn.children():
    if isinstance(layer, nn.Conv2d):
        count += 1  # 记录每个conv的数量
        name = 'conv_{}'.format(count)
        # 用这个数量为其他relu与pool记录数量
    elif isinstance(layer, nn.ReLU):
        name = 'relu_{}'.format(count)
    elif isinstance(layer, nn.MaxPool2d):
        name = 'pool_{}'.format(count)
    else:
        name = 'other_{}'.format(count)
    # 将每层的名字与对象，添加到model中
    model.add_module(name, layer)
print(model)

# 实现图片读取的函数
def image_loader(image_name, target_size):
    image = Image.open(image_name)
    # 重新定义图像尺寸，保持样式图像与内容图像大小一样
    image = image.resize(target_size)
    transform = transforms.ToTensor()
    image = transform(image).unsqueeze(0)  # 将图片转换为张量
    return image
# 读取内容图像与风格图像
