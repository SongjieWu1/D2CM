# D2CM 复现指南

[咖啡店](README.md#replay-the-coffee-shop)使用 TAR-7B 采样的视觉 ID，[午夜列车](README.md#reconstruct-midnight-express)使用 LlamaGen 编码输入图像。两个示例都使用 D2CM-LlamaGen 权重、种子 42 和 50 步 DDIM。请在仓库根目录执行命令，每次使用新的输出目录。

## 环境与权重

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export CKPT="models/d2cm-llamagen.ckpt"
```

D2CM-LlamaGen 是配套 LlamaGen VQ 分词器的 D2CM 模型。请将 `CKPT` 指向完整的模型文件，已有文件无需改名。仓库不含权重，当前没有公开下载链接。[英文说明](README.md#model-weights)提供了 SHA-256 校验命令。回放咖啡店和重建列车时刻表只需要这一份模型文件，无需额外的 YAML 配置。

## 咖啡店 · 512 × 512

[原始提示词](examples/tar/prompt.txt)为 “In a coffee shop, a menu board with 'Specials', a cup labeled 'Coffee'.”

要查看首页同一组视觉 ID 的解码效果，直接运行下面的命令。输入为 [32 × 32 的视觉 ID 和初始噪声](examples/tar/ids.json)，无需安装 TAR。

```bash
python -m d2cm.infer tokens --backend tar --checkpoint "$CKPT" \
  --source examples/tar/ids.json --size 512 --steps 50 --seed 42 \
  --compare --out runs/coffee
```

打开 `runs/coffee/comparison/0.png`，左图为原生 VQ 解码结果，右图为 D2CM。

## 午夜列车 · 1024 × 1024

```bash
python -m d2cm.infer reconstruct --kind llamagen --checkpoint "$CKPT" \
  --source selected_image/midnight-express.png --size 1024 --steps 50 --seed 42 \
  --compare --out runs/railway
```

打开 `runs/railway/comparison/0.png`，从左到右依次为输入、VQ 重建和 D2CM 重建。[文字原稿](examples/midnight-express.txt)仅供核对。换图时请修改 `--source` 和 `--out`，非正方形输入会缩放至正方形。

## 从提示词生成

如需从提示词开始生成，按 [TAR 安装与权重下载](README.md#generate-from-text)准备第二个环境与模型文件，再运行下面的脚本。

```bash
bash inference/tar/run_d2cm.sh
```

输出保存在 `runs/coffee-new/comparison.png`。更换提示词、使用 1024 分辨率或导出视觉 ID 的方法见 [TAR 接入说明](inference/tar/README.md)。

## 训练设置

- 每张图先缩放至 512×512，转为 RGB 并归一化到 [−1, 1]。本版训练配置为 `llamagen-512`，所有卡、所有批次固定使用 512×512，两条特征路径使用同一张图。推理尺寸仍可单独选择。
- VQ 提取码本向量 Zq 和解码特征 Zd。两者经融合后进入 ControlNet。扩散目标为 SD VAE 采样得到的连续潜变量上的噪声，使用空文本条件。
- 唯一损失为噪声预测 MSE。构造目标噪声时，给每个样本的每个通道叠加一个系数为 0.1 的高斯随机偏置。训练未使用 L1 或 LPIPS 损失。
- 训练融合模块、ControlNet、U-Net 上采样模块和输出部分。冻结 VQ、VAE、CLIP 和 U-Net 输入与中间部分。完整模型可训练参数为 873,759,876。
- 沿用旧脚本的 FP32、AdamW、学习率 1e-5、每卡 4 张、每卡 16 个数据加载进程和 8 卡启动方式。默认上限 800,000 步，每 10,000 步及最后一步保存。D2CM-LlamaGen 权重保存于第 90,000 步。新代码默认种子为 42。

## 用 D2CM-LlamaGen 权重检查一次更新

沿用上面导出的 `CKPT`。完整的 Lightning 权重已含 VQ、U-Net、VAE、CLIP、ControlNet 和融合模块。这里从已有参数新建 AdamW 优化器，步数从零计。原权重只读。

```bash
CUDA_VISIBLE_DEVICES=0 python -m d2cm.train \
  --checkpoint "$CKPT" --data selected_image/midnight-express.png \
  --batch 1 --workers 0 --steps 1 --out runs/check
```

日志中应出现 `step=1`、分辨率、`rank0_mse` 和 `Saved`。每个保存目录约需 9.8 GiB。请始终使用新的输出目录。用刚保存的训练参数重建图片可检查加载路径。

```bash
CUDA_VISIBLE_DEVICES=0 python -m d2cm.infer reconstruct \
  --kind llamagen --checkpoint "$CKPT" \
  --weights runs/check/step-0000001/learned.safetensors \
  --source selected_image/midnight-express.png --size 512 --steps 50 --out runs/check-recon
```

在咖啡店的 token 回放命令中加上 `--weights runs/check/step-0000001/learned.safetensors` 并换一个输出目录，就能用更新后的参数解码同一组 ID。

## 双卡试跑

使用随包的两张图，每卡每步一张，共跑两步。检查日志中的 `size=512` 以及 `runs/check-ddp/step-0000002/` 下的权重和优化器文件。

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 BATCH_SIZE=1 \
NUM_WORKERS=0 STEPS=2 OUTPUT_DIR=runs/check-ddp \
bash scripts/tokenizer/train_tokenizer.sh --checkpoint "$CKPT"
```

## 从 SD 1.5 初始化新训练

准备本地 Diffusers 格式的 SD 1.5，包含 unet、vae、text_encoder 和 tokenizer 子目录。准备对应的 [LlamaGen VQ](https://huggingface.co/peizesun/llamagen_t2i)。例如将图片放在 data/images，data/train.json 写成 `["a.jpg", "b/c.png"]`。也可直接用 `--data data/images` 加载文件夹。无需文本标注。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 -m d2cm.train \
  --sd weights/sd15 --vq weights/vq_ds16_t2i.pt \
  --data data/train.json --root data/images --steps 90000 --out runs/train
```

这个入口从 SD 复制 ControlNet 编码器并将残差输出和融合输出投影置零。若有完整的初始化权重，可用 `--checkpoint` 指定该文件，替代 `--sd` 和 `--vq`。严格复现实验还需要历史初始化、训练清单、数据及随机状态。

## 断点继续

固定分辨率训练与历史混合分辨率训练使用不同配置。要切换到固定 512，可通过 `--checkpoint` 加载完整权重，或搭配相同的基础模型使用 `--weights` 加载已训练部分，重新建立优化器。断点继续仅适用于相同训练配置。保留相同的基础权重、训练集、卡数和每卡 batch。以下示例从第 10,000 步继续至总计 90,000 步。恢复内容包括训练参数、AdamW 状态、更新步数和采样位置。数据加载进程的随机序列可能不同。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 -m d2cm.train \
  --sd weights/sd15 --vq weights/vq_ds16_t2i.pt \
  --data data/train.json --root data/images --steps 90000 \
  --resume runs/train/step-0010000 --out runs/continued
```

`learned.safetensors` 只包含可训练部分，须和训练时的同一套基础权重搭配。只加载参数时用 `--weights`。需要恢复优化器时用 `--resume`。
