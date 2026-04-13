# 仓库目录说明

本文档用于快速说明仓库中各目录与文件的作用，方便继续开发、答辩展示与论文撰写。

## 顶层目录

- `backend/`
  项目主工程。包含 Django 配置、业务 API、图像/视频处理逻辑、模板页面、训练脚本和模型权重。

- `frontend/`
  早期静态前端原型，当前主页面已由 Django 模板提供，但该目录仍保留参考价值。

- `scripts/`
  数据准备与辅助脚本，例如风格数据整理、油画数据下载等。

- `samples/`
  示例图片与示例视频，用于快速测试系统。

- `third_party/`
  引入的第三方模型代码与本地快照。

- `PROJECT_DOC.md`
  面向论文生成工具准备的项目说明总文档。

- `EXPERIMENT_DESIGN.md`
  模型对比、参数消融、性能测试等实验设计说明。

- `system_design_draft.md`
  系统设计章节草稿。

## backend 目录

### 核心工程文件

- `backend/manage.py`
  Django 启动入口。

- `backend/config/settings.py`
  Django 配置文件。

- `backend/config/urls.py`
  全局路由配置。

### 业务代码

- `backend/apps/core/models.py`
  数据模型，包含媒体文件、处理任务、任务参数等定义。

- `backend/apps/core/views.py`
  API 视图，负责任务创建、任务查询、历史记录清理等。

- `backend/apps/core/serializers.py`
  API 序列化逻辑。

- `backend/apps/core/urls.py`
  核心业务路由。

### 服务层

- `backend/apps/core/services/cartoonizer.py`
  图像模型分发与统一推理入口。

- `backend/apps/core/services/video_service.py`
  视频读取、逐帧处理、光流优化、编码输出。

- `backend/apps/core/services/task_runner.py`
  后台任务执行与耗时记录。

- `backend/apps/core/services/render_options.py`
  风格预设、模型匹配、参数控制。

- `backend/apps/core/services/animegan_adapter.py`
  AnimeGAN2 / Face Portrait v2 推理适配。

- `backend/apps/core/services/cartoongan_adapter.py`
  CartoonGAN 推理适配。

- `backend/apps/core/services/whitebox_adapter.py`
  White-box Cartoonization 推理适配。

### 前端模板

- `backend/templates/index.html`
  当前系统主界面，包含上传、摄像头、任务状态、结果预览与历史任务。

### 训练脚本

- `backend/training/animegan_adversarial_finetune.py`
  AnimeGAN2 对抗微调脚本。

- `backend/training/cartoongan_adversarial_finetune.py`
  CartoonGAN 对抗训练脚本。

- `backend/training/whitebox_oil_adversarial_finetune.py`
  油画风格实验脚本。

- `backend/training/prepare_face_portrait_dataset.py`
  人脸专项数据预处理脚本。

- `backend/training/download_hf_face_dataset_sample.py`
  Hugging Face 人脸数据采样下载脚本。

- `backend/training/download_hf_oil_dataset_sample.py`
  Hugging Face 油画数据采样下载脚本。

### 权重文件

- `backend/weights/animegan2_paprika.pt`
- `backend/weights/cartoongan_paprika.pth`
- `backend/weights/face_paint_512_v2.pt`

## third_party 目录

- `third_party/animegan2_snapshot/`
  当前项目运行中真实依赖的 AnimeGAN2 / Face Portrait v2 模型快照。

以下第三方工程当前在主仓库中已忽略，不作为主提交内容：

- `third_party/cartoongan_test/`
- `third_party/whitebox_pytorch/`

## 未纳入仓库的本地目录

这些目录存在于本地开发环境，但已通过 `.gitignore` 排除：

- `dataset/`
  数据集文件，体积较大。

- `backend/training_runs/`
  训练结果、checkpoint、日志和预览图。

- `backend/media/`
  上传文件与生成结果。

- `.conda_env/`
  本地 Conda 环境。

- `.torch-cache/`
  模型缓存。

## 推荐阅读顺序

如果是第一次接手这个仓库，建议按下面顺序查看：

1. `README.md`
2. `PROJECT_DOC.md`
3. `backend/templates/index.html`
4. `backend/apps/core/views.py`
5. `backend/apps/core/services/cartoonizer.py`
6. `backend/apps/core/services/video_service.py`
