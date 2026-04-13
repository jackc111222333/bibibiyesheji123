# Cartoonization System

基于风格迁移的图像及视频卡通化处理系统项目骨架。

## 当前阶段

当前已完成的能力：

- Django 项目骨架与 API 路由
- 异步任务提交、状态轮询、结果查询
- `opencv_cartoon` 图像与视频卡通化基线
- `whitebox` 图像与视频卡通化模型接入
- `animegan` 图像与视频卡通化模型接入
- `cartoongan` 图像与视频卡通化模型接入
- Django 直出网页原型界面
- 项目独立 Conda 环境配置
- GPU 版 PyTorch 环境切换完成

## 目录

- `backend/`: 后端项目与算法服务
- `frontend/`: 早期静态前端原型
- `third_party/`: 引入的第三方模型代码与快照
- `requirements.txt`: Python 依赖
- `environment.yml`: Conda 环境定义

## Conda 环境

已创建项目专用环境：`E:\毕业设计\.conda_env`

激活方式：

```powershell
conda activate E:\毕业设计\.conda_env
```

如果不想激活，也可以直接使用：

```powershell
E:\毕业设计\.conda_env\python.exe backend\manage.py runserver
```

## 当前 GPU 状态

项目环境当前使用：

- `torch 2.5.1+cu124`
- `torchvision 0.20.1+cu124`
- CUDA 可用
- 已识别设备：`NVIDIA GeForce RTX 3060 Laptop GPU`

## 当前模型选项

- `opencv_cartoon`: 无需额外权重，适合先跑通系统
- `whitebox`: 基于 `White-box-Cartoonization-PyTorch` 的已接入模型，已验证图像与视频推理可用
- `animegan`: 基于 `AnimeGAN2` 的已接入模型，当前使用 `paprika` 预训练权重，已验证图像与视频推理可用
- `cartoongan`: 基于 `CartoonGAN-Test-Pytorch-Torch` 的已接入模型，当前使用 `Paprika_net_G_float.pth` 权重，已验证图像与视频推理可用

## 当前权重文件

- `backend\weights\animegan2_paprika.pt`
- `backend\weights\cartoongan_paprika.pth`
- `third_party\whitebox_pytorch\weights\sceneryonly.pth.tar`

## 说明

当前 `whitebox` 使用 `sceneryonly` 权重，更适合风景类图像；`animegan` 和 `cartoongan` 当前均使用 `Paprika` 风格权重，适合用于多模型效果对比实验。
