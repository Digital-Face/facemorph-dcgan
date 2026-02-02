import torch
import torchvision.transforms as transforms
from PIL import Image
import torch.nn.functional as F
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def visualize_segmentation_output(segmentation_output, class_names=None, image_title="Segmentation Output"):
    """
    可视化分割模型的输出，输出为类别概率图，形状为 [1, 11, H, W]。
    :param segmentation_output: 分割模型的输出，形状为 [1, 11, H, W]，即 [batch_size, num_classes, height, width]
    :param class_names: 可选的类别名称列表，默认为 None。如果提供了类别名称，将显示在图表中。
    :param image_title: 图像标题
    """
    # 获取类别概率图，确保是 [num_classes, H, W] 形状
    prob_map = F.softmax(segmentation_output, dim=1)  # 确保通过 softmax 得到概率
    prob_map = prob_map.squeeze(0).detach().cpu().numpy()  # [num_classes, H, W]

    num_classes, H, W = prob_map.shape

    # 创建一个子图来显示所有类别的概率图
    fig, axes = plt.subplots(1, num_classes, figsize=(20, 5))

    for i in range(num_classes):
        ax = axes[i]
        ax.imshow(prob_map[i], cmap='gray')  # 使用灰度显示概率图

        # 如果有类别名称，显示在标题中
        if class_names:
            ax.set_title(f"Class {i}: {class_names[i]}")
        else:
            ax.set_title(f"Class {i}")

        ax.axis('off')

    plt.suptitle(image_title)
    plt.show()


# def generate_face_mask(prob_map, threshold=0.3, important_classes=None):
#     """
#     生成面部区域的掩码，增加对五官等面部细节的权重。
#     :param prob_map: 类别概率图，形状为[1, 11, 64, 64]
#     :param threshold: 用于面部区域的概率阈值，默认是0.3
#     :param important_classes: 列表，定义哪些类别被认为是重要的（如五官）
#     :return: 面部区域的二进制掩码
#     """
#     if important_classes is None:
#         important_classes = [1, 2, 3, 4, 5]  # 默认为：脸，眼睛，鼻子，嘴巴，眉毛
#
#     # 获取各类别的概率图
#     face_mask = torch.zeros_like(prob_map[:, 0, :, :])  # 初始化为全0的mask
#
#     for cls in important_classes:
#         # 对每个重要的类别，检查是否大于阈值，增加到掩码中
#         face_mask += (prob_map[:, cls, :, :] > threshold).float()
#
#     return face_mask.clamp(0, 1)  # 确保掩码范围在0到1之间



def enhanced_omega(F2, generated_image, reference_image, smoothing_factor=0.5, lambda_factor=2.0):
    # 获取F2模型所在的设备
    device = next(F2.parameters()).device
    generated_image = generated_image.to(device)
    reference_image = reference_image.to(device)

    # 通过分割网络获取生成图像和参考图像的分割结果
    generated_segmentation = F2(generated_image)
    reference_segmentation = F2(reference_image)

    # 计算每个像素的类别概率图
    generated_prob_map = torch.softmax(generated_segmentation, dim=1)
    reference_prob_map = torch.softmax(reference_segmentation, dim=1)

    # 计算类别概率图的差异
    diff_map = torch.abs(generated_prob_map - reference_prob_map)

    omega_map = (generated_prob_map + reference_prob_map) / 2.0

    # 差异映射作为加权因子
    omega_map = (1 - diff_map) * omega_map + diff_map * torch.ones_like(omega_map)

    # 对调整后的omega_map进行非线性缩放
    omega_map = torch.tanh(omega_map * 4.0)

    return omega_map


# def enhanced_omega(F2, generated_image, reference_image, smoothing_factor=0.5, lambda_factor=2.0):
#     # 获取分割模型 F2 的设备
#     device = next(F2.parameters()).device
#     generated_image = generated_image.to(device)
#     reference_image = reference_image.to(device)
#
#     # 通过分割网络获取生成图像和参考图像的分割结果，形状为 [1, 11, 64, 64]
#     generated_segmentation = F2(generated_image)
#     reference_segmentation = F2(reference_image)
#
#     # 计算生成图像和参考图像的类别概率图，使用 softmax 将 logits 转为概率
#     generated_prob_map = F.softmax(generated_segmentation, dim=1)
#     reference_prob_map = F.softmax(reference_segmentation, dim=1)
#
#     # 计算类别概率图的差异
#     diff_map = torch.abs(generated_prob_map - reference_prob_map)
#
#     # 生成面部区域掩码，确保面部区域权重更高，背景权重更低
#     important_classes = [1, 2, 3, 4, 5]  # 重要的类别：脸，眼睛，鼻子，嘴巴，眉毛等
#     face_mask = generate_face_mask(reference_prob_map, important_classes=important_classes)
#
#     # 初步权重映射为生成图像和参考图像的类别概率图平均值
#     omega_map = (generated_prob_map + reference_prob_map) / 2.0
#
#     # 使用差异图调整加权映射，同时确保面部区域的权重提升
#     omega_map = omega_map * (1 + lambda_factor * diff_map)
#
#     # 将面部区域掩码应用到权重映射中，面部区域权重保持不变，背景区域的权重降低
#     omega_map = omega_map * face_mask + omega_map * (1 - face_mask) * smoothing_factor
#
#     # 非线性缩放，将权重映射限制在合理范围内
#     omega_map = torch.tanh(omega_map * 2.0)  # 这里使用2.0，避免过度缩小面部权重
#
#     return omega_map




# 保存函数
def save_generated_image(generated_image, save_path):
    image = generated_image.clone().squeeze(0).detach()

    # 直接保存图像，不进行任何归一化或反归一化处理
    image = image.clamp(0, 1)  # 确保像素值在 0 和 1 之间
    image = transforms.ToPILImage()(image)

    # 保存图像
    image.save(save_path)
    print(f"Final generated image saved at: {save_path}")


def load_image(image_path):
    preprocess = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229]),
    ])
    image = Image.open(image_path).convert('RGB')
    image = preprocess(image).unsqueeze(0)
    image.requires_grad = True
    return image

