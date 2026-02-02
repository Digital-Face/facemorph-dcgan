import torch
import os
import torch.nn.functional as F
import torch.optim as optim
from LightCNN.light_cnn import LightCNN_29Layers_v2
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from config_iterative.self_attention import ExponentialMovingAverage, DynamicLossWeighting
from config_iterative.Various_tools import enhanced_omega, save_generated_image, load_image
from torchvision.transforms.functional import adjust_contrast
import numpy as np
import dlib, cv2
from PIL import Image

# 加载人脸识别模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '')  # 去掉 "module." 前缀
        new_state_dict[new_key] = v
    return new_state_dict


def load_lightcnn_model(device):
    lightcnn = LightCNN_29Layers_v2()
    try:
        checkpoint = torch.load('./LightCNN_29Layers_V2_checkpoint.pth', map_location=device)
        state_dict = checkpoint.get('state_dict', checkpoint)
        state_dict = remove_module_prefix(state_dict)
        lightcnn.load_state_dict(state_dict, strict=False)
        lightcnn = lightcnn.to(device).eval()

        # 关闭梯度计算
        for param in lightcnn.parameters():
            param.requires_grad = False

        print("LightCNN Model loaded successfully.")
    except Exception as e:
        print(f"加载LightCNN模型时出错: {e}")
        lightcnn = None
    return lightcnn


def initialize_segmentation_model(device):
    try:
        image_processor = SegformerImageProcessor.from_pretrained("jonathandinu/face-parsing")
        segmentation_model = SegformerForSemanticSegmentation.from_pretrained("jonathandinu/face-parsing")
        segmentation_model.to(device)

        # 关闭梯度计算
        for param in segmentation_model.parameters():
            param.requires_grad = False

        return image_processor, segmentation_model
    except Exception as e:
        print(f"初始化分割模型时出错: {e}")
        return None, None

def load_model(model_path, device):
    try:
        model = torch.load(model_path, map_location=device)
        model.to(device)  # 确保模型移动到设备上
        # model.eval()

        for param in model.parameters():
            param.requires_grad = False

        print("Generation Model loaded successfully.")
        return model
    except Exception as e:
        print(f"加载模型时出错 {model_path}: {e}")
        return None

def load_average_face_parameters(filepath):
    try:
        params = np.loadtxt(filepath, delimiter=",")
        return params
    except Exception as e:
        print(f"加载平均脸参数时出错: {e}")
        return None


def rgb_to_grayscale(image):
    transform = transforms.Grayscale(num_output_channels=1)
    return transform(image)

# 保证从图像中提取的区域尺度一致，以便于后续的处理和比较
def crop_or_pad_region(region, target_height, target_width, min_size=16):
    _, _, height, width = region.shape
    pad_height = max(min_size, target_height) - height
    pad_width = max(min_size, target_width) - width

    if pad_height > 0 or pad_width > 0:
        region = F.pad(region, (0, pad_width, 0, pad_height), mode='constant', value=0)
    return region[:, :, :max(min_size, target_height), :max(min_size, target_width)]  # 确保裁剪到目标尺寸

# 利用人脸关键点提取出图像中的特定人脸特征区域，调用 crop_or_pad_region 来调整这些区域的尺寸
def extract_face_region(image, landmarks, region_name, min_size=16):
    if region_name == 'eyes':
        left_eye = image[:, :, landmarks.part(36).y:landmarks.part(41).y+1, landmarks.part(36).x:landmarks.part(39).x+1]
        right_eye = image[:, :, landmarks.part(42).y:landmarks.part(47).y+1, landmarks.part(42).x:landmarks.part(45).x+1]

        target_height = max(left_eye.shape[2], right_eye.shape[2])
        target_width = max(left_eye.shape[3], right_eye.shape[3])

        left_eye = crop_or_pad_region(left_eye, target_height, target_width, min_size)
        right_eye = crop_or_pad_region(right_eye, target_height, target_width, min_size)

        return torch.cat([left_eye, right_eye], dim=3)  # 将左右眼连接起来
    elif region_name == 'nose':
        nose = image[:, :, landmarks.part(27).y:landmarks.part(33).y+1, landmarks.part(31).x:landmarks.part(35).x+1]
        return crop_or_pad_region(nose, nose.shape[2], nose.shape[3], min_size)
    elif region_name == 'mouth':
        mouth = image[:, :, landmarks.part(48).y:landmarks.part(57).y+1, landmarks.part(48).x:landmarks.part(54).x+1]
        return crop_or_pad_region(mouth, mouth.shape[2], mouth.shape[3], min_size)
    return image


# 面部识别损失 L1
def facial_recognition_loss(F1, generated_image, reference_image, landmarks):
    loss = 0
    regions = ['eyes', 'nose', 'mouth']

    for region in regions:
        gen_region = extract_face_region(generated_image, landmarks, region)
        ref_region = extract_face_region(reference_image, landmarks, region)

        gen_region_gray = rgb_to_grayscale(gen_region)
        ref_region_gray = rgb_to_grayscale(ref_region)

        gen_region_gray = gen_region_gray.to(device)
        ref_region_gray = ref_region_gray.to(device)

        gen_features, _ = F1(gen_region_gray)
        ref_features, _ = F1(ref_region_gray)

        gen_features = F.normalize(gen_features, p=2, dim=1)
        ref_features = F.normalize(ref_features, p=2, dim=1)

        cosine_similarity = F.cosine_similarity(gen_features, ref_features)
        region_loss = 1 - cosine_similarity.mean()
        loss += region_loss

    return loss / len(regions)  # 平均每个区域的损失


# 分割损失 L2
def improved_segmentation_loss(F2, generated_image, reference_image, omega):
    generated_image = generated_image.to(F2.device)
    reference_image = reference_image.to(F2.device)

    # 获取语义分割特征图
    generated_features = F2(generated_image).logits
    reference_features = F2(reference_image).logits

    loss = 0
    # 遍历每个层次的特征图
    for gen_feat, ref_feat in zip(generated_features, reference_features):
        # 使用加权映射ω计算L1损失
        loss += F.l1_loss(omega * gen_feat, omega * ref_feat)

    return loss / len(generated_features)  # 平均每层的损失


def keypoint_alignment_loss(generated_image, reference_image, landmarks):
    loss = 0
    keypoints = ['eyes', 'nose', 'mouth']

    for region in keypoints:
        gen_region = extract_face_region(generated_image, landmarks, region)
        ref_region = extract_face_region(reference_image, landmarks, region)

        loss += F.mse_loss(gen_region, ref_region)

    return loss / len(keypoints)


# 总损失函数
def total_loss(generated_image, reference_image, F1, F2, omega, landmarks, initial_alpha=1.0, beta=0.5, alpha_max=3.0):
    generated_image = generated_image.to(device)
    reference_image = reference_image.to(device)

    # 面部特征区域的识别损失
    L1 = facial_recognition_loss(F1, generated_image, reference_image, landmarks)

    # 计算 omega map
    omega_map = enhanced_omega(F2, generated_image, reference_image)

    # 全局分割损失
    L2 = improved_segmentation_loss(F2, generated_image, reference_image, omega_map)

    # 关键点对齐损失
    L3 = keypoint_alignment_loss(generated_image, reference_image, landmarks)

    # 动态调整 alpha，并限制其最大值
    alpha = initial_alpha * (L2.item() / (L1.item() + 1e-6)) ** beta
    alpha = min(alpha, alpha_max)

    # 总体损失
    total_loss = alpha * L1 + 0.5 * L2 + 0.5 * L3  # 你可以根据需要调整L3的权重

    print(f"alpha: {alpha}, L1: {L1.item()}, L2: {L2.item()}, L3: {L3.item()}, Total Loss: {total_loss.item()}")

    return total_loss



def optimize_facial_parameters(G, F1, F2, initial_parameters, reference_image, max_iterations=50, learning_rate=0.02,
                               weight_decay=1e-5, accumulation_steps=4, save_folder='generated_images', landmarks=None):
    # 创建保存图像的文件夹
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # 打印调试信息
    print(f"max_iterations: {max_iterations}")
    print(f"initial_parameters: {initial_parameters}, type: {type(initial_parameters)}")

    # 确保 max_iterations 是一个整数
    if isinstance(max_iterations, torch.Tensor):
        if max_iterations.numel() == 1:  # 检查 max_iterations 是否是单元素张量
            max_iterations = int(max_iterations.item())
        else:
            raise ValueError("max_iterations should be a single-element tensor or an integer")
    else:
        max_iterations = int(max_iterations)  # 如果不是张量，则直接转换为整数

    # 确保 initial_parameters 是适当的张量
    if not isinstance(initial_parameters, torch.Tensor):
        initial_parameters = torch.tensor(initial_parameters, dtype=torch.float32).to(device)

    parameters = initial_parameters.clone().detach().to(device).requires_grad_(True)

    optimizer = optim.AdamW([parameters], lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iterations, eta_min=1e-6)

    for iteration in range(max_iterations):
        optimizer.zero_grad()
        print(f"Iteration {iteration + 1}:")

        reshaped_parameters = parameters.view(1, 301, 1, 1)
        reshaped_parameters = reshaped_parameters.to(device)
        reshaped_parameters.retain_grad()
        generated_image = G(reshaped_parameters)
        print(f"生成图像 grad_fn: {generated_image.grad_fn}")

        # 动态计算 omega
        omega_map = enhanced_omega(F2, generated_image, reference_image)

        # 计算总损失
        loss = total_loss(generated_image, reference_image, F1, F2, omega_map, landmarks, iteration)
        print(f"Total loss: {loss.item()}")

        # 正常的反向传播
        loss.backward()

        # 梯度累积
        if (iteration + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_([parameters], max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            print(f"Gradients accumulated and optimizer step applied at iteration {iteration + 1}.")

        optimizer.step()
        # print(f"步骤后的参数: {parameters}")
        scheduler.step()


        with torch.no_grad():
            parameters.clamp_(0, 1)
            print(f"归一化后的参数: {parameters}")

        # 保存当前迭代生成的图像
        save_image_path = os.path.join(save_folder, f'iteration_{iteration + 1}.png')
        save_generated_image(generated_image, save_image_path)
        print(f"Generated image saved at iteration {iteration + 1} to {save_image_path}")

        if iteration % 5 == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.8

    return parameters


# 主函数
def main():
    # 1. 加载模型
    lightcnn = load_lightcnn_model(device)
    if lightcnn is None:
        return

    image_processor, F2 = initialize_segmentation_model(device)
    if F2 is None:
        return

    G = load_model(r"D:\ImgsToFace\ImgsToFace\imitator_models\imitator_epoch_500.pth", device)
    if G is None:
        return

    # 2. 加载图像和平均脸参数
    image_path = './input_image/a4cb40c174686c902a89dab369596a9.png'  # 替换为你的本地图像路径

    # 使用OpenCV加载图像
    input_photo = cv2.imread(image_path)
    if input_photo is None:
        print(f"Error reading image: {image_path}")
        return

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error reading image in grayscale: {image_path}")
        return

    # 初始化dlib的模型
    predictor_model = 'shape_predictor_68_face_landmarks.dat'
    face_detector = dlib.get_frontal_face_detector()
    face_shape_predictor = dlib.shape_predictor(predictor_model)

    # 检测人脸并进行对齐
    detections = face_detector(img, 1)
    if len(detections) == 0:
        print('No face detected in the image')
        return

    detection = detections[0]
    landmarks = face_shape_predictor(img, detection)
    padding = 0.6  # 可根据需要调整
    image = dlib.get_face_chip(input_photo, landmarks, size=512, padding=padding)
    align_img_path = './align.jpg'
    cv2.imwrite(align_img_path, image)
    reference_image = Image.open(align_img_path)

    # 将 reference_image 转换为 PyTorch 张量并移动到适当的设备
    transform = transforms.ToTensor()
    with torch.no_grad():
        reference_image = transform(reference_image).unsqueeze(0).to(device)


    # 继续进行平均脸参数加载和优化
    average_face_params_path = 'AverageFace.txt'  # 替换为你的平均脸参数路径
    initial_parameters = load_average_face_parameters(average_face_params_path)
    if initial_parameters is None:
        return

    optimized_parameters = optimize_facial_parameters(
        G,
        lightcnn,
        F2,
        initial_parameters,
        reference_image,
        max_iterations=50,
        learning_rate=0.02,
        weight_decay=1e-5,
        accumulation_steps=4,
        landmarks = landmarks  # 传递人脸标志点
    )

    # 4. 使用优化后的参数生成最终图片
    reshaped_parameters = optimized_parameters.view(1, 301, 1, 1)
    generated_image = G(reshaped_parameters)

    # 5. 保存最终生成的图片
    save_image_path = 'fake_image.png'  # 替换为保存生成图片的路径
    save_generated_image(generated_image, save_image_path)

    print(f"Final generated image saved at: {save_image_path}")


# 运行主函数
if __name__ == "__main__":
    main()

