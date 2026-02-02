'''
面部参数迭代优化过程
初始化面部参数
1初始化：
使用“平均脸”来初始化面部参数。这意味着对于连续参数部分，初始值为0.5，对于离散参数部分，初始值为0（即不激活任何离散参数）。
离散参数采用One-Hot编码表示，优化时通过softmax函数进行平滑处理。softmax函数公式为：
                            h(x,β)=eβxk / ∑D′i=1 eβxi

其中，𝐷′是离散参数的维度，β 控制平滑程度，论文中将β 设为100以加速优化过程。
损失函数
2损失函数设计：
判别损失（Discriminative Loss）：用于测量生成的面部与输入照片在全局外观上的相似度。使用Light CNN-29 v2模型提取面部特征向量，然后计算余弦距离：
                            L1(x,yr)=1−cos(F1(G(x)),F1(yr))
面部内容损失（Facial Content Loss）：用于测量生成面部与输入照片在局部细节上的相似度。通过面部语义分割网络提取面部语义特征，并计算不同面部组件的位置和形状差异：
                            L 2(x,y r)=∥ω(G(x))F 2(G(x))−ω(yr)F2(yr)∥1
最终损失函数为两者的加权和：
                            LS(x,yr)=αL1+L2
其中，参数α 用于平衡两个任务的重要性。
参数更新

3梯度下降优化：
使用梯度下降法不断更新面部参数，以最小化损失函数 𝐿𝑆(𝑥,𝑦𝑟)LS(x,yr)：
                            𝑥←𝑥 - 𝜇 ∂𝐿𝑆 / ∂𝑥
其中，学习率 μ 设置为10，最大迭代次数为50。
在每次迭代后，将参数投影到合法范围内（例如，对于连续参数，将其限制在0到1之间）
xi←max(0,min(xi,1))

优化过程总结
阶段I：训练模拟器 G，面部识别网络𝐹1和面部分割网络𝐹2
阶段II：固定G，F1和F2，初始化并更新面部参数x，直到达到最大迭代次数。
这个迭代优化过程通过不断调整面部参数，使生成的游戏角色面部图像与输入的真实照片在全局外观和局部细节上都尽可能相似
'''

import torch
import os
import torch.nn.functional as F
import torch.optim as optim
from LightCNN.light_cnn import LightCNN_29Layers_v2
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from config_iterative.Various_tools import enhanced_omega, save_generated_image, load_image, \
    visualize_segmentation_output
import torchvision
from torchvision.models.resnet import ResNet50_Weights
from model.face_segmentation import face_segmentation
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
        # 加载你训练的语义分割模型权重
        if os.path.exists('./Segmentation_model/model_epoch_300.pth'):
            # 加载模型权重
            checkpoint = torch.load('./Segmentation_model/model_epoch_300.pth', map_location=device)
            model_state_dict = checkpoint['model_dict']

            # 使用ResNet50作为基础网络
            resnet = torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)
            F2_model = face_segmentation(resnet)  # face_segmentation 是模型结构定义

            # 加载模型权重
            F2_model.load_state_dict(model_state_dict)
            F2_model.to(device)

            # 设置为评估模式
            F2_model.eval()

            # 关闭梯度计算
            for param in F2_model.parameters():
                param.requires_grad = False

            return F2_model
        else:
            print("模型文件不存在")
            return None
    except Exception as e:
        print(f"初始化分割模型时出错: {e}")
        return None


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


def apply_softmax_to_discrete_params(discrete_params, beta=100):
    """
    对离散面部参数应用softmax函数进行平滑处理
    :param discrete_params: 未处理的离散参数
    :param beta: 控制平滑程度的超参数，默认为100
    :return: 经过softmax平滑后的离散参数
    """
    # 乘以 beta 来控制平滑程度
    return F.softmax(discrete_params * beta, dim=-1)


def rgb_to_grayscale(image):
    transform = transforms.Grayscale(num_output_channels=1)
    return transform(image)


# 面部识别损失 L1
# 面部识别损失 L1，增加相似度输出
def facial_recognition_loss(F1, generated_image, reference_image):
    # 将图像转换为灰度图像
    transform = transforms.Grayscale(num_output_channels=1)
    generated_image_gray = transform(generated_image)
    reference_image_gray = transform(reference_image)

    generated_image_gray = generated_image_gray.to(device)
    reference_image_gray = reference_image_gray.to(device)

    # 提取特征
    gen_features, _ = F1(generated_image_gray)
    ref_features, _ = F1(reference_image_gray)

    # 计算特征之间的余弦相似度
    gen_features = F.normalize(gen_features, p=2, dim=1)
    ref_features = F.normalize(ref_features, p=2, dim=1)

    # 计算并返回余弦相似度
    cosine_similarity = F.cosine_similarity(gen_features, ref_features)
    similarity_mean = cosine_similarity.mean().item()

    # 打印或记录相似度
    # print(f"Cosine Similarity: {similarity_mean}")

    # 损失为1减去相似度
    loss = 1 - similarity_mean
    return loss, similarity_mean


# 分割损失 L2
def improved_segmentation_loss(F2, generated_image, reference_image, omega):
    # 获取模型 F2 的设备
    device = next(F2.parameters()).device

    generated_image = generated_image.to(device)
    reference_image = reference_image.to(device)

    # 使用你的分割模型对生成图像和参考图像进行前向传播
    generated_features = F2(generated_image)  # 输出 64x64x11 的特征图
    # print(generated_features.shape)
    reference_features = F2(reference_image)  # 输出 64x64x11 的特征图
    # print(reference_features.shape)
    # generated_features = generated_features[:, :-1, :, :]
    # reference_features = reference_features[:, :-1, :, :]
    # omega = omega[:, :-1, :, :]

    generated_features = generated_features[:, 6:7, :, :]
    reference_features = reference_features[:, 6:7, :, :]
    omega = omega[:, 1:2, :, :]
    loss = 0
    # 对生成的特征图和参考特征图进行逐层对比计算
    for gen_feat, ref_feat in zip(generated_features, reference_features):
        # 使用加权映射omega计算L1损失
        # loss += F.l1_loss(omega * gen_feat, omega * ref_feat)
        loss += F.l1_loss( gen_feat, ref_feat)

    return loss / len(generated_features)


# 总损失函数
# 总损失函数
def total_loss(generated_image, reference_image, F1, F2, omega, landmarks, alpha=0.5):
    generated_image = generated_image.to(device)
    reference_image = reference_image.to(device)

    # 面部特征区域的识别损失，返回 L1 损失和余弦相似度
    L1, cosine_similarity = facial_recognition_loss(F1, generated_image, reference_image)

    # 使用训练的分割模型计算分割损失
    omega_map = enhanced_omega(F2, generated_image, reference_image)
    L2 = improved_segmentation_loss(F2, generated_image, reference_image, omega_map)

    b = torch.tensor(0.5, requires_grad=False)
    # 打印 alpha 和损失值，方便调试
    # print(f"Fixed Alpha: {b}, L1: {L1}, L2: {L2}")

    # 总体损失：使用固定的 alpha 计算总损失 b * L1
    total_loss = L2
    return total_loss, cosine_similarity


def visualize_omega(omega_map, iteration):
    # 将Omega map转换为numpy格式，方便可视化
    omega_np = omega_map.cpu().detach().numpy()

    # 绘制权重图
    plt.figure(figsize=(10, 5))
    plt.imshow(omega_np[0][0], cmap='viridis')  # 可视化第一个通道的权重
    plt.colorbar()
    plt.title(f"Omega Map at Iteration {iteration}")
    plt.show()


def process_facial_parameters(raw_params, continuous_count=275, discrete_count=26, beta=100):
    """
    将输入的面部参数分为连续参数和离散参数，并对离散参数进行softmax平滑处理
    :param raw_params: 原始的面部参数向量
    :param continuous_count: 连续型参数的数量，默认为275
    :param discrete_count: 离散型参数的数量，默认为26
    :param beta: 控制离散参数的平滑程度
    :return: 经过处理后的连续型参数和离散型参数的拼接
    """
    # 确保输入参数是 torch 张量
    if not isinstance(raw_params, torch.Tensor):
        raw_params = torch.tensor(raw_params, dtype=torch.float32)

    # 前275个是连续型参数，范围在[0, 1]
    continuous_params = raw_params[:continuous_count]

    # 从276到301是离散型参数
    discrete_params = raw_params[continuous_count:continuous_count + discrete_count]

    # 对离散参数应用softmax进行平滑处理
    processed_discrete_params = apply_softmax_to_discrete_params(discrete_params, beta=beta)

    # 将连续型参数和处理后的离散型参数重新组合
    final_params = torch.cat((continuous_params, processed_discrete_params), dim=0)

    return final_params


def optimize_facial_parameters(G, F1, F2, initial_parameters, reference_image, max_iterations=100, learning_rate=0.01,
                               weight_decay=1e-5, save_folder='generated_images', landmarks=None):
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

    # 这里对面部参数进行平滑处理，然后再转换成张量
    processed_parameters = process_facial_parameters(initial_parameters, continuous_count=275, discrete_count=26,
                                                     beta=100)

    # 确保 parameters 是 torch 张量并将其设置为可求导
    parameters = torch.tensor(processed_parameters, dtype=torch.float32).to(device).requires_grad_(True)

    optimizer = optim.AdamW([parameters], lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iterations, eta_min=1e-6)

    cosine_similarities = []

    for iteration in range(max_iterations):
        optimizer.zero_grad()
        print(f"Iteration {iteration + 1}:")

        reshaped_parameters = parameters.view(1, 301, 1, 1)
        reshaped_parameters = reshaped_parameters.to(device)
        reshaped_parameters.retain_grad()
        generated_image = G(reshaped_parameters)
        # print(f"生成图像 grad_fn: {generated_image.grad_fn}")

        # 动态计算 omega
        omega_map = enhanced_omega(F2, generated_image, reference_image)
        if iteration % 10 == 0:  # 每10次迭代可视化一次
            visualize_omega(omega_map, iteration)

        # 在每10次迭代时可视化分割结果
        if iteration % 10 == 0:
            generated_segmentation = F2(generated_image)  # 分割生成的图像
            reference_segmentation = F2(reference_image)  # 分割参考图像

            # 可视化生成图像的分割结果
            class_names = ['Background', 'Face', 'Eyes', 'Nose', 'Mouth', 'Eyebrows', 'Ears', 'Hair', 'Neck', 'Beard',
                           'Other']
            visualize_segmentation_output(generated_segmentation, class_names,
                                          image_title=f"Generated Image Segmentation at Iteration {iteration + 1}")

            # 可视化参考图像的分割结果
            visualize_segmentation_output(reference_segmentation, class_names,
                                          image_title=f"Reference Image Segmentation at Iteration {iteration + 1}")

        # 计算总损失
        loss, cosine_similarity = total_loss(generated_image, reference_image, F1, F2, omega_map, landmarks, iteration)
        print(f"Total loss: {loss.item()}")

        # 记录余弦相似度
        cosine_similarities.append(cosine_similarity)
        # print(f"Cosine Similarity at iteration {iteration}: {cosine_similarity}")

        # 反向传播
        loss.backward()

        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            # 限制参数范围到 [0, 1] 之间
            parameters.clamp_(0, 1)
            # print(f"归一化后的参数: {parameters}")

        # 保存当前迭代生成的图像
        save_image_path = os.path.join(save_folder, f'iteration_{iteration + 1}.png')
        save_generated_image(generated_image, save_image_path)
        # print(f"Generated image saved at iteration {iteration + 1} to {save_image_path}")

        if iteration % 5 == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.8

    # 绘制余弦相似度的变化曲线
    plt.figure()
    plt.plot(range(max_iterations), cosine_similarities, label="Cosine Similarity")
    plt.xlabel('Iteration')
    plt.ylabel('Cosine Similarity')
    plt.title('Cosine Similarity Over Iterations')
    plt.legend()
    plt.show()

    return parameters


# 主函数
def main():
    # 1. 加载模型
    lightcnn = load_lightcnn_model(device)
    if lightcnn is None:
        return

    F2 = initialize_segmentation_model(device)
    if F2 is None:
        return

    G = load_model(r"D:\ImgsToFace\ImgsToFace\imitator_models\imitator_epoch_500.pth", device)
    if G is None:
        return

    # 2. 加载图像和平均脸参数
    image_path = './input_image/1.png'  # 替换为你的本地图像路径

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

    # 此时 dlib 已经对齐图像 `image`，接下来将其用于人脸识别模型和分割模型
    reference_image = Image.open(align_img_path)

    # 将 reference_image 转换为 PyTorch 张量并移动到适当的设备
    # transform = transforms.Compose([
    #     transforms.Resize((512, 512)),
    #     transforms.ToTensor(),
    #     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # ])
    transform = transforms.ToTensor()
    with torch.no_grad():
        reference_image_tensor = transform(reference_image).unsqueeze(0).to(device)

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
        reference_image_tensor,  # 使用对齐后的图像
        max_iterations=100,
        learning_rate=0.01,
        weight_decay=1e-5,
        landmarks=landmarks  # 传递人脸标志点
    )

    # 4. 使用优化后的参数生成最终图片
    reshaped_parameters = optimized_parameters.view(1, 301, 1, 1)
    generated_image = G(reshaped_parameters)

    # 5. 保存最终生成的图片
    save_image_path = 'fake_image.png'  # 替换为保存生成图片的路径
    save_generated_image(generated_image, save_image_path)

    # print(f"Final generated image saved at: {save_image_path}")


# 运行主函数
if __name__ == "__main__":
    main()

'''
详细说明
1初始化面部参数：
continuous_params和discrete_params分别表示连续和离散的面部参数。离散参数通过softmax进行平滑处理。

2损失函数：
判别损失discriminative_loss计算生成面部图像和输入照片的面部特征之间的余弦距离。
面部内容损失facial_content_loss计算生成面部图像和输入照片的面部分割特征之间的L1损失。

3梯度下降优化：
使用AdamW优化器不断更新面部参数，最大迭代次数为50。
每次迭代后，将连续参数限制在[0, 1]范围内。

4生成模型和特征提取：
imitator生成面部图像。
get_face_embeddings和get_face_segmentation分别从生成的面部图像中提取特征嵌入和面部分割特征。

通过上述步骤，可以按照论文中的方法迭代优化面部参数，生成与输入照片高度相似的游戏角色。
'''
