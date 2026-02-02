import torch
import torchvision
from torch import nn
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from PIL import Image
import os
import cv2
from torchvision.transforms import ToPILImage, ToTensor
import numpy as np
import torch.optim as optim
import torch.nn.functional as F
from LightCNN.light_cnn import LightCNN_29Layers_v2,network_29layers_v2,mfm,group,resblock
from torchvision import transforms
import dlib
import pandas as pd

alpha = 0.01

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path, device):
    try:
        model = torch.load(model_path, map_location=device)
        model.to(device)  # 确保模型移动到设备上
        return model
    except Exception as e:
        print(f"加载模型时出错 {model_path}: {e}")
        return None

# 加载人脸分割模型
def initialize_segmentation_model(device):
    try:
        image_processor = SegformerImageProcessor.from_pretrained("jonathandinu/face-parsing")
        segmentation_model = SegformerForSemanticSegmentation.from_pretrained("jonathandinu/face-parsing")
        segmentation_model.to(device)
        return image_processor, segmentation_model
    except Exception as e:
        print(f"初始化分割模型时出错: {e}")
        return None, None


G = load_model(r"D:\ImgsToFace\ImgsToFace\imitator_models\imitator_epoch_500.pth", device)

print("G模型参数:")
for name, param in G.named_parameters():
    print(name, param.requires_grad)
G.eval()

image_processor, F2 = initialize_segmentation_model(device)
Resize = transforms.Resize((128, 128))  # LightCNN期望输入大小为128x128
l1loss = nn.L1Loss(reduction='mean')

if F2 is not None:
    num_labels = F2.config.num_labels
    weight_template = torch.zeros((1, num_labels, 66, 66)).to(device)
    important_parts = [1, 4, 5, 6, 7, 8, 9]
    for part in important_parts:
        weight_template[0, part, :, :] = 1.0


#读取图片
def process_image(image, processor, device):
    if not isinstance(image, Image.Image):
        raise ValueError(f"Invalid image type: {type(image)}. Expected PIL.Image.Image.")
    inputs = processor(images=image, return_tensors="pt").to(device)
    return inputs


#相似度计算方法
def calculateCosineSimilarity(a, b):
    return torch.sum(a * b, dim=-1) / (torch.norm(a, p=2, dim=-1) * torch.norm(b, p=2, dim=-1))


#加载LightCNN模型
def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '')  # 去掉 "module." 前缀
        new_state_dict[new_key] = v
    return new_state_dict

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


# 递归循环获取LightCNN29 V2的前向传播过程
def forward_debug(module, x):
    outputs = []
    x = x.to(device)  # 确保输入在同一个设备上
    for name, layer in module._modules.items():
        try:
            print(f"Layer {name} input shape: {x.shape}")
            if hasattr(layer, 'weight') and layer.weight is not None:
                layer = layer.to(device)  # 确保权重在同一个设备上
                print(f"Layer {name} weight shape: {layer.weight.shape}")

            # 处理Sequential类型的层，递归调用forward_debug
            if isinstance(layer, nn.Sequential):
                for sub_name, sub_layer in layer._modules.items():
                    x = forward_debug(sub_layer, x)[-1][1]
            else:
                x = layer(x)
                outputs.append((name, x))
                print(f"Output of layer {name}: {x.shape}, grad_fn: {x.grad_fn}, requires_grad: {x.requires_grad}")

            if name == 'group4':
                x = F.max_pool2d(x, 16)  # 使用更大的池化核来减少特征图尺寸
                print(f"After final pooling: {x.shape}")
                x = x.view(x.size(0), -1)
                print(f"Shape before fc: {x.shape}")
                outputs[-1] = (name, x)

        except Exception as e:
            print(f"Error in layer {name}: {e}")
            print(f"Layer details: {layer}")
            print(f"Layer input: {x}")
            break

    return outputs

#计算人脸识别模型的损失与相似度
def calculateDiscriminativeLoss(fake_img_tensor, real_img_tensor, model, device):
    fake_img_pil = ToPILImage()(fake_img_tensor[0].cpu())
    real_img_pil = ToPILImage()(real_img_tensor[0].cpu())
    fake_img_pil_gray = fake_img_pil.convert('L')
    real_img_pil_gray = real_img_pil.convert('L')
    fake_img_gray = fake_img_pil_gray.resize((128, 128))
    real_img_gray = real_img_pil_gray.resize((128, 128))
    fake_img_gray_tensor = torch.unsqueeze(ToTensor()(fake_img_gray).to(device), dim=0)
    real_img_gray_tensor = torch.unsqueeze(ToTensor()(real_img_gray).to(device), dim=0)

    print("Fake image tensor shape: ", fake_img_gray_tensor.shape)
    print("Real image tensor shape: ", real_img_gray_tensor.shape)

    fake_embeddings = forward_debug(model, fake_img_gray_tensor.to(device))  # 确保输入在同一个设备上
    real_embeddings = forward_debug(model, real_img_gray_tensor.to(device))  # 确保输入在同一个设备上

    fake_embedding = fake_embeddings[-1][1]
    real_embedding = real_embeddings[-1][1]

    cosine_sim = F.cosine_similarity(fake_embedding, real_embedding)
    discriminative_loss = 1 - cosine_sim

    print(f"Discriminative loss shape: {discriminative_loss.shape}, grad_fn: {discriminative_loss.grad_fn}")
    return discriminative_loss.mean()

# 分割模型损失计算与相似度
def calculateFacialContentLoss(fake_img_tensor, real_img_tensor, processor, model, weight_template, alpha):
    fake_img_pil = ToPILImage()(fake_img_tensor[0].cpu())
    real_img_pil = ToPILImage()(real_img_tensor[0].cpu())

    fake_inputs = process_image(fake_img_pil, processor, device)
    real_inputs = process_image(real_img_pil, processor, device)

    fake_seg = model(**fake_inputs).logits
    real_seg = model(**real_inputs).logits

    fake_seg = torch.nn.functional.interpolate(fake_seg, size=fake_img_tensor.shape[2:], mode='bilinear', align_corners=False)
    real_seg = torch.nn.functional.interpolate(real_seg, size=real_img_tensor.shape[2:], mode='bilinear', align_corners=False)

    cosine_sim = calculateCosineSimilarity(fake_seg, real_seg)
    L1 = 1 - cosine_sim

    weight = torch.nn.functional.interpolate(weight_template, size=fake_seg.shape[2:], mode='nearest')
    L2 = nn.L1Loss()(fake_seg * weight, real_seg * weight)

    loss = alpha * L1 + L2

    return loss.mean()

#计算总损失
def calculateTotalLoss(fake_img_tensor, real_img_tensor, alpha=0.1,beta=0.5,gamma=1.0):
    discriminative_loss = calculateDiscriminativeLoss(fake_img_tensor, real_img_tensor, lightcnn,device)
    print(f"Discriminative loss: {discriminative_loss.item()}, requires_grad: {discriminative_loss.requires_grad}")

    facial_content_loss = calculateFacialContentLoss(fake_img_tensor, real_img_tensor, image_processor, F2, weight_template, gamma)
    print(f"Facial content loss: {facial_content_loss.item()}, requires_grad: {facial_content_loss.requires_grad}")
    total_loss = alpha * discriminative_loss + beta * facial_content_loss
    print(f"Total loss: {total_loss.item()}, requires_grad: {total_loss.requires_grad}")

    print(f"Total loss grad_fn: {total_loss.grad_fn}")

    # 确认损失函数依赖于 x
    if total_loss.grad_fn is None:
        print("Warning: total_loss does not have a grad_fn. It might not depend on x.")
    return total_loss




def save_fake_img_to_csv(fake_img_np, iteration):
    df = pd.DataFrame(fake_img_np.reshape(-1, fake_img_np.shape[-1]))
    csv_path = os.path.join(os.path.dirname(__file__), f'fake_{iteration}.csv')
    df.to_csv(csv_path, index=False)
    print(f"数据保存到 {csv_path}")

# 保存图片
def generateImitatorImage(x, iteration):
    try:
        fake_img = G(x)
        print(f"fake_img grad_fn: {fake_img.grad_fn}")
        print(f"G的输出 (迭代 {iteration}):", fake_img)
        fake_img_copy = fake_img.clone().detach()  # 创建一个副本
        fake_img_np = fake_img_copy.cpu().numpy()
        save_fake_img_to_csv(fake_img_np, iteration)

        to_pil = ToPILImage()
        fake_img_pil = to_pil(fake_img[0].cpu())
        fake_img_path = os.path.join(os.path.dirname(__file__), f'fake_{iteration}.png')
        fake_img_pil.save(fake_img_path)
        print(f"保存的图像位于 {fake_img_path}")
    except Exception as e:
        print(f"Error saving image: {e}")

predictor_model = 'shape_predictor_68_face_landmarks.dat'
face_detector = dlib.get_frontal_face_detector()
face_shape_predictor = dlib.shape_predictor(predictor_model)

# 加载平均脸参数
def load_average_face_parameters(filepath):
    params = np.loadtxt(filepath, delimiter=",")
    return params

#初始化捏脸参数
def initialize_face_parameters(average_params, param_count, input_shape):
    face_params = average_params[:param_count].reshape(input_shape)
    face_params = torch.from_numpy(face_params).float().to(device)
    face_params.requires_grad = True  # 确保 requires_grad 为 True
    return face_params

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
    transforms.ToTensor()
])


# 总人脸参数优化函数
def optimize_face_parameters(image_path, average_face_path, num_iterations=80, learning_rate=0.001):
    # 使用OpenCV读取图像
    input_photo = cv2.imread(image_path)
    if input_photo is None:
        print(f"Error reading image: {image_path}")
        return

    # 如果不是 RGB 模式，则转换为 RGB。
    input_img = Image.open(image_path)
    if input_img.mode != 'RGB':
        input_img = input_img.convert('RGB')
    input_img = transform(input_img)
    input_img_tensor = torch.unsqueeze(input_img.to(device), dim=0)
    print('input_img_tensor shape', input_img_tensor.shape)

    #加载存储在文件中的平均人脸参数。
    average_face_params = load_average_face_parameters(average_face_path)
    param_count = len(average_face_params)
    print(f"加载带有param_count的平均捏脸参数: {param_count}")

    # 将平均人脸参数重塑为所需的形状 input_shape。
    input_shape = (1, param_count, 1, 1)
    # 初始化优化参数 x 并设置 requires_grad 为 True，以确保可以计算梯度。
    x = initialize_face_parameters(average_face_params, param_count, input_shape)
    x.requires_grad = True
    x.retain_grad()
    print(f"Initial x shape: {x.shape}, requires_grad: {x.requires_grad}, is_leaf: {x.is_leaf}")

    # 使用随机输入验证生成模型 G 的输出形状是否符合预期
    dummy_input = torch.randn(1, param_count, 1, 1).to(device)
    dummy_output = G(dummy_input)
    print(f"试验生成模型的输出能力: {dummy_output.shape}")

    # 优化器
    optimizer = optim.Adam([{'params': [x], 'lr': learning_rate}, {'params': G.parameters()}], lr=learning_rate)
    # 学习率衰减
    scheduler_lr = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)  # 定义学习率调度器，每 20 步降低学习率一半。

    # 迭代80次找到最优解
    for i in range(num_iterations):
        optimizer.zero_grad()

        # 通过生成模型 G 生成假图像，并调整其大小以匹配输入图像的形状。
        fake_img = G(x)
        fake_img = torch.nn.functional.interpolate(fake_img, size=input_img_tensor.shape[2:], mode='bilinear', align_corners=False)
        assert fake_img.shape == input_img_tensor.shape, "fake_img形状必须与input_img_tensor形状匹配"

        print(f"迭代时的假图像形状 {i}: {fake_img.shape}")

        # 计算总损失
        loss = calculateTotalLoss(fake_img, input_img_tensor)
        print('反向传播前的损失', loss)

        assert loss.requires_grad, "损失应该有requires_grad=True"
        print(f"Loss at iteration {i}: {loss.item()}")

        # 打印反向传播之前的调试信息
        print(f"x before backward at iteration {i}: {x}, requires_grad: {x.requires_grad}")
        print(f"x.is_leaf: {x.is_leaf}")
        print(f"x.grad_fn: {x.grad_fn}")
        print("Before backward")
        print(f"x grad: {x.grad}")
        print(f"fake_img grad: {fake_img.grad}")

        # 反向传播
        loss.backward()

        # 打印反向传播之后的调试信息
        print(f"x after backward at iteration {i}: {x}, requires_grad: {x.requires_grad}")
        print(f"x.grad after backward: {x.grad}")
        print("After backward")
        print(f"x grad: {x.grad}")
        print(f"fake_img grad: {fake_img.grad}")

        if x.grad is None:
            print("Gradients are None.")
        else:
            print(f"Iteration {i + 1}, Loss: {loss.item()}")
            print(f"Gradients: {x.grad}")

        optimizer.step()
        scheduler_lr.step()

        print(f"x after optimizer.step at iteration {i}: {x}")

        # 每 50 次迭代或最后一次迭代时，生成并保存假图像。
        if i % 50 == 0 or i == num_iterations - 1:
            generateImitatorImage(x, i + 1)

    # 将 x 的值限制在 [0, 1] 范围内，并生成最终的假图像。
    x = x.clamp(0.0, 1.0)
    generateImitatorImage(x, num_iterations)

def main():
    input_photo_path = 'input_image/134cf27adf81633a222f41956fa0dfc.png'
    average_face_path = './AverageFace.txt'

    if not os.path.exists(input_photo_path):
        print(f"File not found: {input_photo_path}")
        return

    optimize_face_parameters(input_photo_path, average_face_path)

if __name__ == "__main__":
    main()
