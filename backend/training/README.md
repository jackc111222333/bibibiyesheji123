# AnimeGAN2 微调运行说明

## 1. 训练脚本位置

- `backend/training/animegan_finetune.py`

## 2. 当前训练方式说明

当前脚本采用轻量微调方案：

- 使用现有 AnimeGAN2 预训练权重初始化生成器；
- 使用内容损失、风格损失和总变分损失进行第一轮风格微调；
- 目标是快速验证当前自建数据集是否能够推动风格迁移效果改善。

说明：
- 这不是完整的对抗训练版本；
- 这是当前阶段最适合毕业设计快速实验的版本；
- 跑通后可以继续升级为更完整的 GAN 微调方案。

## 3. 运行前准备

确认以下目录中已有图片：

- `dataset/photo_content/train`
- `dataset/photo_content/val`
- `dataset/anime_style/train`

确认以下权重文件存在：

- `backend/weights/animegan2_paprika.pt`

## 4. 推荐第一轮训练命令

在项目根目录执行：

```powershell
E:\毕业设计\.conda_env\python.exe backend\training\animegan_finetune.py ^
  --photo-train dataset/photo_content/train ^
  --photo-val dataset/photo_content/val ^
  --anime-train dataset/anime_style/train ^
  --pretrained-weight backend/weights/animegan2_paprika.pt ^
  --output-dir backend/training_runs/animegan2_finetune_run1 ^
  --image-size 256 ^
  --batch-size 4 ^
  --epochs 20 ^
  --learning-rate 1e-4
```

## 5. 训练输出位置

训练完成后，会在输出目录下生成：

- `checkpoints/`：每轮保存的模型
- `previews/`：每轮验证图对比结果
- `train.log`：训练日志

例如：

- `backend/training_runs/animegan2_finetune_run1/checkpoints/`
- `backend/training_runs/animegan2_finetune_run1/previews/`
- `backend/training_runs/animegan2_finetune_run1/train.log`

## 6. 如何判断训练是否正常

训练过程中你应该能看到类似输出：

```text
epoch=1 content=... style=... tv=...
```

同时 `previews/` 目录下会逐步生成：

- `epoch_001.jpg`
- `epoch_002.jpg`
- ...

如果这些文件能正常出现，说明训练主流程已经跑通。

## 7. 当前推荐做法

第一轮不要急着跑很多次，先完成：

1. 跑一轮 20 epoch；
2. 查看 `previews/` 中各轮效果；
3. 从中挑出风格最好的一轮；
4. 再决定是否扩充数据或微调参数。

## 8. ????????????

?????????????????????????????

```powershell
$env:TORCH_HOME='E:\????\.torch-cache'
E:\????\.conda_env\python.exe backend\training\animegan_finetune.py ^
  --photo-train dataset/photo_content/train ^
  --photo-val dataset/photo_content/val ^
  --anime-train dataset/anime_style/train ^
  --pretrained-weight backend/weights/animegan2_paprika.pt ^
  --output-dir backend/training_runs/animegan2_finetune_run2_strong ^
  --image-size 384 ^
  --batch-size 4 ^
  --epochs 40 ^
  --learning-rate 5e-5 ^
  --content-weight 0.3 ^
  --style-weight 10.0 ^
  --tv-weight 1e-4
```

???
- ?????????????????????
- ?????????? `--batch-size` ?? `2`?
- ?????????????????????????????
