import torch
import os
from torchvision import transforms


device = (
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

# 加载模型
def load_model(model_path, device):
    try:
        model = torch.load(model_path, map_location=device).to(device)
        model.eval()  # 确保模型在推理模式
        return model
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        return None

# 转换为PIL图像
ToPILImage = transforms.ToPILImage()
G = load_model("imitator_models/imitator_epoch_500.pth", device)

# 读取捏脸参数文件
def load_face_params(file_path):
    try:
        with open(file_path, 'r') as file:
            line = file.readline().strip()
            # 去掉多余的空格，并过滤非数字字符
            params = [float(value.strip()) for value in line.split(',') if value.strip().replace('.', '', 1).isdigit()]
            return params
    except Exception as e:
        print(f"Error reading face parameters from {file_path}: {e}")
        return None

# 将参数转换为模型输入张量，并确保维度一致
def params_to_tensor(params, expected_dim):
    if len(params) > expected_dim:
        params = params[:expected_dim]  # 截取前expected_dim个参数
    elif len(params) < expected_dim:
        raise ValueError(f"Expected {expected_dim} dimensions, but got {len(params)}")
    tensor = torch.tensor(params, dtype=torch.float32).unsqueeze(0).unsqueeze(2).unsqueeze(3)  # 增加批次、通道、高度和宽度维度
    return tensor

# 生成并保存图片
def generate_imitator_image(params, iteration, expected_dim):
    try:
        x = params_to_tensor(params, expected_dim).to(device)  # 确保输入也在正确的设备上
        with torch.no_grad():  # 关闭梯度计算，节省内存和计算资源
            fake_img = G(x)
            fake_img_pil = ToPILImage(fake_img[0].cpu())
            fake_img_path = os.path.join(os.path.dirname(__file__), f'fake_{iteration}.png')
            fake_img_pil.save(fake_img_path)
            print(f"Saved image at {fake_img_path}")
    except Exception as e:
        print(f"Error generating or saving image: {e}")

# 示例使用
face_params = load_face_params(r'D:\ImgsToFace\ImgsToFace\data\engine\male\test\inputs\1717301500.txt')
expected_dim = 301  # 设定模型期望的输入维度
if face_params:
    try:
        generate_imitator_image(face_params, 1, expected_dim)
    except ValueError as e:
        print(e)