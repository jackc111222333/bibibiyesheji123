# 图像及视频卡通化处理系统

基于风格迁移与深度学习的本科毕业设计项目，面向图像与视频卡通化处理场景，支持多风格预设、多模型切换、视频时序优化、摄像头采集、历史任务回看与结果下载。

## 项目简介

本项目实现了一个可运行的 Web 系统，目标是将真实图像或视频转换为特定风格的卡通化结果。系统围绕论文课题“基于风格迁移的图像及视频卡通化处理系统的设计与实现”展开，既包含前后端完整流程，也包含模型接入、训练实验与性能优化。

当前系统支持：

- 图像卡通化与视频卡通化统一处理
- 日系动漫、美式漫画、油画三类风格预设
- 多模型与多训练版本切换
- 视频光流时序一致性优化
- 摄像头拍照与短视频录制
- 历史任务分页查看、清理与耗时记录

## 已集成模型

- `AnimeGAN2`
  主要用于日系动漫风格，支持多个训练 checkpoint 版本对比。
- `CartoonGAN`
  主要用于美式漫画风格。
- `Face Portrait v2`
  面向人脸近景场景的专项风格化模型，仅支持图像。
- `Oil AnimeGAN2`
  用于油画风格实验与对比。

## 技术栈

- 后端：`Django`、`Django REST framework`
- 图像/视频处理：`OpenCV`、`FFmpeg`
- 深度学习：`PyTorch`
- 前端：Django 模板直出页面
- 运行环境：Windows + Conda + CUDA

## 当前能力

### 系统层

- Django 项目结构与 API 路由
- 异步任务提交、状态轮询、结果查询
- 图像与视频统一媒体处理流程
- 历史任务分页与清理
- 耗时记录与结果下载

### 算法层

- 多模型图像卡通化
- 视频逐帧卡通化
- 基于光流的时序一致性优化
- 视频分辨率档位控制（原始/1080p/720p）
- 浏览器录制短视频时长/FPS 修正

### 实验层

- AnimeGAN2 场景风格训练与版本对比
- CartoonGAN 漫画风格训练实验
- 油画风格训练实验
- 人脸专项数据集构建与 Face Portrait v2 接入

## 快速启动

### 1. 环境

项目使用独立 Conda 环境：

```powershell
conda activate E:\毕业设计\.conda_env
```

如果不激活环境，也可以直接调用环境内 Python：

```powershell
E:\毕业设计\.conda_env\python.exe E:\毕业设计\backend\manage.py runserver --noreload
```

### 2. 访问地址

启动后访问：

[http://127.0.0.1:8000/](http://127.0.0.1:8000/)

### 3. 数据库迁移

如需重新初始化数据库：

```powershell
E:\毕业设计\.conda_env\python.exe E:\毕业设计\backend\manage.py migrate
```

## 目录结构

项目主要目录如下：

- `backend/`
  Django 后端、推理服务、模板页面、训练脚本与模型权重。
- `frontend/`
  早期静态前端原型。
- `scripts/`
  数据准备与辅助处理脚本。
- `samples/`
  示例输入文件。
- `third_party/`
  第三方模型代码快照与依赖。
- `PROJECT_DOC.md`
  为论文写作准备的项目说明文档。
- `EXPERIMENT_DESIGN.md`
  实验设计说明。
- `system_design_draft.md`
  系统设计章节草稿。

更详细的目录说明见：

- `REPO_STRUCTURE.md`

## 权重与大文件说明

当前仓库保留了项目运行所需的关键权重文件：

- `backend/weights/animegan2_paprika.pt`
- `backend/weights/cartoongan_paprika.pth`
- `backend/weights/face_paint_512_v2.pt`

以下内容已通过 `.gitignore` 排除，不进入主仓库：

- `dataset/` 数据集
- `backend/training_runs/` 训练结果
- `backend/media/` 媒体输入输出
- `.conda_env/` 与缓存目录
- 本地论文文档与压缩包

## 论文写作相关文档

如果后续要继续写论文，优先使用这些文件：

- `PROJECT_DOC.md`
  面向论文生成工具的项目素材总文档。
- `EXPERIMENT_DESIGN.md`
  实验设计与对比思路。
- `system_design_draft.md`
  系统设计章节草稿。

## 当前已知边界

- `Face Portrait v2` 目前适合单人、近景、脸部居中的图像。
- 油画风模型仍以实验性质为主，质量还有提升空间。
- 视频链路当前仍是逐帧推理，光流法主要用于减少闪烁，不是视频专用生成网络。

## 后续可扩展方向

- 增加更完整的模型量化/轻量化实验
- 补充更高质量的人脸动漫风格训练集
- 优化油画风专用风格迁移路线
- 增加更多实验统计指标与可视化结果
