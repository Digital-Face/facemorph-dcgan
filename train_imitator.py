import os.path
from model.imitator import imitator
import torch
import torch.optim as optim
from torch import nn
from utils.FaceMorphDataset import FaceMorphDataReader
import torchvision
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from PIL import Image


# 自定义权重初始化
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# def main():
#     # 全局参数定义
#     # Number of GPUs available. Use 0 for CPU mode.
#     ngpu = 1
#
#     # Decide which device we want to run on
#     device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
#
    # # 捏脸参数通道数
    # nz = 400
#
#     # 训练参数
#     epoch = 500
#     batch_size = 16
#
#     # 学习率，每 50 epcohs 需要衰减 10%
#     learning_rate = 0.01
#     momentum = 0.9
#
#     # 加载数据
#     root_dir = "./data/engine/male"
#
#     # 由于生成器最后一层 Tanh() 会将输出范围改为(-1,1), 因此将图片通过Normalize()进行变化
#     train_data = FaceMorphDataReader(root_dir, True,
#                                      torchvision.transforms.Compose([
#                                          torchvision.transforms.ToTensor()]))
#     # test_data = FaceMorphDataReader(root_dir, False, torchvision.transforms.ToTensor())
#
#     print(len(train_data))
#
#     # 数据加载器的工作人员数量
#     workers = 2
#
#     train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=workers)
#     # test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=True, num_workers=workers)
#
#     # 定义捏脸参数模仿网络G
#     # 接续训练
#     if os.path.exists("./imitator.pth"):
#         G = torch.load("./imitator.pth")
#
#         # Handle multi-GPU if desired
#         if (device.type == 'cuda') and (ngpu > 1):
#             G = nn.DataParallel(G, list(range(ngpu)))
#     else:
#         G = imitator(nz).to(device)
#
#         # Handle multi-GPU if desired
#         if (device.type == 'cuda') and (ngpu > 1):
#             G = nn.DataParallel(G, list(range(ngpu)))
#         G.apply(weights_init)
#
#     # 定义损失函数
#     loss_fn = nn.L1Loss(reduction='mean').to(device)
#
#     # 定义优化器
#     opitimizer = torch.optim.SGD(G.parameters(), lr=learning_rate, momentum=momentum)
#
#     scheduler_lr = torch.optim.lr_scheduler.StepLR(opitimizer, step_size=50, gamma=0.9)  # 设置学习率下降策略
#
#     # 记录训练的总次数
#     total_train_step = 0
#
#     # 训练循环
#     for i in range(epoch):
#         # print(len(train_dataloader))
#         for inputs, imgs in train_dataloader:
#
#             inputs = inputs.to(device)
#             imgs = imgs.to(device)
#
#             G.zero_grad()
#             outputs = G(inputs)
#
#             # E {|| G - engine ||1}
#             loss = loss_fn(outputs, imgs)
#
#             # 反向传播
#             loss.backward()
#             opitimizer.step()
#
#             # debug 信息
#             total_train_step = total_train_step + 1
#             print("训练次数：{}，Loss:{}".format(total_train_step, loss.item()))
#
#         scheduler_lr.step()
#
#     torch.save(G, "./imitator_500.pth")



# 感知损失，通过计算在特征空间中真实图像与输出图像之间的差异，来促进生成图像的质量
class PerceptualLoss(nn.Module):
    def __init__(self, feature_extractor):
        super(PerceptualLoss, self).__init__()
        self.feature_extractor = feature_extractor

    def forward(self, output, target):
        output_features = self.feature_extractor(output)  # 提取输出图像特征
        target_features = self.feature_extractor(target)  # 提取真实图像特征
        loss = nn.functional.mse_loss(output_features, target_features)  # 使用MSE用做损失计算之间的误差
        return loss


def main():
    print("Starting main function...")
    ngpu = 1
    device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
    print(f"Using device: {device}")

    nz = 301
    epochs = 500
    batch_size = 16
    learning_rate = 0.0002
    beta1 = 0.5

    # 加载数据
    root_dir = "./data/engine/male"
    train_data = FaceMorphDataReader(root_dir, True, torchvision.transforms.Compose([torchvision.transforms.ToTensor()]))
    print(f"Training data size: {len(train_data)}")

    print(len(train_data))

    workers = 2
    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=workers)

    print("DataLoader initialized.")

    if os.path.exists("./imitator.pth"):
        print("Loading existing model...")
        G = torch.load("./imitator.pth")
        if (device.type == 'cuda') and (ngpu > 1):
            G = nn.DataParallel(G, list(range(ngpu)))
    else:
        print("Initializing new model...")
        G = imitator(nz).to(device)
        if (device.type == 'cuda') and (ngpu > 1):
            G = nn.DataParallel(G, list(range(ngpu)))
        G.apply(weights_init)

    print("Model ready.")

    vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:16].eval().to(
        device)
    for param in vgg.parameters():
        param.requires_grad = False
    perceptual_loss_fn = PerceptualLoss(vgg).to(device)

    print("Perceptual loss function initialized.")

    optimizer = optim.Adam(G.parameters(), lr=learning_rate, betas=(beta1, 0.999))
    scheduler_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.9)

    print("Optimizer and scheduler initialized.")

    epoch_losses = []

    for epoch in range(epochs):
        epoch_loss = 0
        print(f"Starting epoch {epoch + 1}/{epochs}")
        for batch_idx, (inputs, imgs) in enumerate(train_dataloader):
            inputs = inputs.to(device)
            imgs = imgs.to(device)

            G.zero_grad()
            outputs = G(inputs)

            perceptual_loss = perceptual_loss_fn(outputs, imgs)
            l1_loss = nn.L1Loss()(outputs, imgs)
            loss = perceptual_loss + l1_loss

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch + 1}, Batch {batch_idx}, Loss: {loss.item()}")

        scheduler_lr.step()

        epoch_loss /= len(train_dataloader)
        epoch_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs} finished, Loss: {epoch_loss}")

        if (epoch + 1) % 50 == 0:
            torch.save(G, f"./imitator_epoch_{epoch + 1}.pth")

    torch.save(G, "./imitator_final.pth")

    plt.plot(range(1, epochs + 1), epoch_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Over Epochs")
    plt.savefig("training_loss.png")
    plt.show()


# class PerceptualLoss(nn.Module):
#     def __init__(self, feature_extractor):
#         super(PerceptualLoss, self).__init__()
#         self.feature_extractor = feature_extractor
#
#     def forward(self, output, target):
#         output_features = self.feature_extractor(output)
#         target_features = self.feature_extractor(target)
#         loss = nn.functional.mse_loss(output_features, target_features)
#         return loss
#
# class FaceMorphDataReader(torch.utils.data.Dataset):
#     def __init__(self, root_dir, transform=None):
#         self.root_dir = root_dir
#         self.transform = transform
#
#     def __len__(self):
#         return len(os.listdir(self.root_dir))
#
#     def __getitem__(self, idx):
#         img_name = os.path.join(self.root_dir, os.listdir(self.root_dir)[idx])
#         image = Image.open(img_name)
#         if self.transform:
#             image = self.transform(image)
#         return image
#
#
# def main():
#     ngpu = 1
#     device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
#
#     nz = 301  # 输入捏脸参数的大小
#     epochs = 500
#     batch_size = 16
#     learning_rate = 0.0002
#     beta1 = 0.5
#
#     root_dir = "./data/engine/male"
#     train_data = FaceMorphDataReader(root_dir, transform=torchvision.transforms.Compose([
#         torchvision.transforms.ToTensor(),
#         torchvision.transforms.RandomHorizontalFlip(),
#         torchvision.transforms.RandomCrop(128, padding=4)
#     ]))
#     train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=2)
#
#     G = DCGAN_Generator(nz).to(device)
#     G.apply(weights_init)
#
#     D = DCGAN_Discriminator().to(device)
#     D.apply(weights_init)
#
#     vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:16].eval().to(device)
#     for param in vgg.parameters():
#         param.requires_grad = False
#     perceptual_loss_fn = PerceptualLoss(vgg).to(device)
#
#     optimizerG = optim.Adam(G.parameters(), lr=learning_rate, betas=(beta1, 0.999))
#     optimizerD = optim.Adam(D.parameters(), lr=learning_rate, betas=(beta1, 0.999))
#
#     scheduler_lrG = torch.optim.lr_scheduler.StepLR(optimizerG, step_size=50, gamma=0.9)
#     scheduler_lrD = torch.optim.lr_scheduler.StepLR(optimizerD, step_size=50, gamma=0.9)
#
#     real_label = 1
#     fake_label = 0
#
#     epoch_losses = []
#
#     for epoch in range(epochs):
#         epoch_loss = 0
#         for batch_idx, imgs in enumerate(train_dataloader):
#             imgs = imgs.to(device)
#             batch_size = imgs.size(0)
#
#             # 更新判别器
#             D.zero_grad()
#             real_output = D(imgs).view(-1)
#             real_labels = torch.full((batch_size,), real_label, dtype=torch.float, device=device)
#             fake_labels = torch.full((batch_size,), fake_label, dtype=torch.float, device=device)
#
#             noise = torch.randn(batch_size, nz, 1, 1, device=device)
#             fake_imgs = G(noise)
#
#             d_loss_real = nn.BCELoss()(real_output, real_labels)
#             fake_output = D(fake_imgs.detach()).view(-1)
#             d_loss_fake = nn.BCELoss()(fake_output, fake_labels)
#
#             d_loss = d_loss_real + d_loss_fake
#             d_loss.backward()
#             optimizerD.step()
#
#             # 更新生成器
#             G.zero_grad()
#             fake_output = D(fake_imgs).view(-1)
#             perceptual_loss = perceptual_loss_fn(fake_imgs, imgs)
#             adversarial_loss = nn.BCELoss()(fake_output, real_labels)
#             g_loss = perceptual_loss + adversarial_loss
#
#             g_loss.backward()
#             optimizerG.step()
#
#             epoch_loss += g_loss.item()
#
#             if batch_idx % 100 == 0:
#                 print(f"Epoch [{epoch+1}/{epochs}] Batch [{batch_idx}/{len(train_dataloader)}] Loss D: {d_loss.item()}, Loss G: {g_loss.item()}")
#
#         scheduler_lrG.step()
#         scheduler_lrD.step()
#
#         epoch_loss /= len(train_dataloader)
#         epoch_losses.append(epoch_loss)
#         print(f"Epoch [{epoch+1}/{epochs}] Loss G: {epoch_loss}")
#
#         if (epoch + 1) % 50 == 0:
#             torch.save(G.state_dict(), f"./imitator_epoch_{epoch + 1}.pth")
#
#     torch.save(G.state_dict(), "./imitator_final.pth")
#
#     plt.plot(range(1, epochs + 1), epoch_losses)
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss")
#     plt.title("Training Loss Over Epochs")
#     plt.savefig("training_loss.png")
#     plt.show()


if __name__ == "__main__":
    main()