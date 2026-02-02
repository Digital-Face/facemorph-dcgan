# 面部分割模型训练
import os.path

from model.face_segmentation import face_segmentation
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
import torchvision
from utils.FaceSegmentationDataset import FaceSegmentationDataReader
from torch.utils.data import DataLoader
from torchvision.models.resnet import ResNet50_Weights, Bottleneck
import matplotlib.pyplot as plt


# 保存模型的函数
def save_model(save_path, iteration, optimizer, model, scheduler):
    torch.save({'iteration': iteration,
                'optimizer_dict': optimizer.state_dict(),
                'model_dict': model.state_dict(),
                'scheduler': scheduler.state_dict()},
                save_path)
    print(f"Model saved at {save_path}")

# 加载模型的函数
def load_model(save_name, optimizer, model, scheduler):
    model_data = torch.load(save_name)
    model.load_state_dict(model_data['model_dict'])
    optimizer.load_state_dict(model_data['optimizer_dict'])
    scheduler.load_state_dict(model_data['scheduler'])
    print("Model loaded successfully")

def evaluate_model(model, dataloader, device):
    model.eval()  # 切换到评估模式
    total_loss = 0.0
    loss_fn = nn.CrossEntropyLoss().to(device)

    with torch.no_grad():  # 关闭梯度计算
        for label_resize, img in dataloader:
            img = img.to(device)
            label_resize = torch.argmax(label_resize,dim=1).to(device)  # 转换为类别索引模式

            outputs = model(img)
            outputs = F.interpolate(outputs, size=(label_resize.size(1), label_resize.size(2)), mode='bilinear', align_corners=False)
            loss = loss_fn(outputs, label_resize)
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    return avg_loss

def main():
    # 全局参数定义
    ngpu = 1
    device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
    epoch = 500
    batch_size = 16
    learning_rate = 0.001
    momentum = 0.9
    workers = 2

    # 定义模型保存的文件夹路径
    save_dir = './Segmentation_model'
    os.makedirs(save_dir, exist_ok=True)  # 如果文件夹不存在则创建

    # 加载数据集
    train_datasets = FaceSegmentationDataReader(root_dir="./data/helen", is_train=True, resize=512)
    test_datasets = FaceSegmentationDataReader(root_dir="./data/helen", is_train=False, resize=512)

    train_dataloader = DataLoader(train_datasets, batch_size=batch_size, shuffle=True, num_workers=workers)
    test_dataloader = DataLoader(test_datasets, batch_size=batch_size, shuffle=False, num_workers=workers)

    # 定义模型
    model = torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)
    F2 = face_segmentation(model).to(device)

    # 复制预训练参数
    pretrain_dict = model.state_dict()
    model_dict = F2.state_dict()
    state_dict = {k: v for k, v in pretrain_dict.items() if k in model_dict.keys()}
    F2.load_state_dict(state_dict, False)

    if (device.type == 'cuda') and (ngpu > 1):
        F2 = nn.DataParallel(F2, list(range(ngpu)))

    loss_fn = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(F2.parameters(), lr=learning_rate, momentum=momentum)
    scheduler_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9)

    total_train_step = 0
    torch.cuda.empty_cache()

    # 初始化列表来记录每个 epoch 的平均损失
    train_loss_list = []
    test_loss_list = []

    # 训练循环
    for i in range(epoch):
        F2.train()  # 切换到训练模式
        epoch_loss = 0.0  # 初始化本 epoch 的训练损失
        for label_resize, img in train_dataloader:
            img = img.to(device)
            # 将标签从 one-hot 编码转换为类别索引
            label_resize = torch.argmax(label_resize, dim=1).to(device)  # (batch_size, height, width)
            # print('label_resize', label_resize)

            # print('label_resize shape', label_resize.shape)

            F2.zero_grad()
            outputs = F2(img)

            # 调整模型输出的尺寸以匹配标签的尺寸
            outputs = F.interpolate(outputs, size=(label_resize.size(1), label_resize.size(2)), mode='bilinear',
                                    align_corners=False)
            # print('outputs', outputs)
            # print('outputs shape', outputs.shape)

            loss = loss_fn(outputs, label_resize)

            # 反向传播
            loss.backward()
            optimizer.step()

            total_train_step += 1
            epoch_loss += loss.item()  # 累加本 epoch 的训练损失
            print(f"训练次数：{total_train_step}，Loss: {loss.item()}")

        # 计算并记录本 epoch 的平均训练损失
        average_train_loss = epoch_loss / len(train_dataloader)
        train_loss_list.append(average_train_loss)
        print(f'Epoch [{i + 1}/{epoch}], Train Loss: {average_train_loss:.4f}')

        # 在测试集上评估并记录损失
        average_test_loss = evaluate_model(F2, test_dataloader, device)
        test_loss_list.append(average_test_loss)
        print(f'Epoch [{i + 1}/{epoch}], Test Loss: {average_test_loss:.4f}')

        scheduler_lr.step()

        # 每50个epoch保存一次模型
        if (i + 1) % 50 == 0:
            save_path = os.path.join(save_dir, f'model_epoch_{i + 1}.pth')
            save_model(save_path, i, optimizer, F2, scheduler_lr)

    # 绘制并保存训练和测试损失变化图
    plt.figure()
    plt.plot(range(1, epoch + 1), train_loss_list, label='Training Loss')
    plt.plot(range(1, epoch + 1), test_loss_list, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Test Loss over Epochs')
    plt.legend()
    plt.savefig('./loss_plot.png')
    plt.show()

    # 最终保存模型
    final_model_path = os.path.join(save_dir, 'face_segmentation_final.pth')
    torch.save(F2, final_model_path)
    print(f"Final model saved at {final_model_path}")

if __name__ == "__main__":
    main()
