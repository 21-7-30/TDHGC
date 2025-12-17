# GCTD 项目技术报告

## 项目概述

**GCTD (Graph Condensation via Tensor Decomposition)** 是一个基于张量分解的图压缩/浓缩框架，通过将大规模图压缩成小规模图来加速图神经网络（GNN）训练，同时保持模型性能。

### 核心思想

使用 **CP 张量分解** 将原始图的邻接矩阵压缩：
- **原始图**: N × N 邻接矩阵
- **压缩表示**: A (N × N') × G (N' × N' × R)
- **重构**: A × G × A^T ≈ 原始邻接矩阵

其中：
- N: 原始节点数
- N': 压缩后节点数 (N × reduction_rate)
- R: 张量切片数（增强视图数量）

---

## 项目结构

```
gctd/
├── README.md                    # 项目说明文档
├── wandb_example.yml            # W&B 超参数搜索配置文件
├── data/                        # 数据集存储目录（自动创建）
├── src/
│   ├── __init__.py
│   ├── train.py                 # 主训练脚本（入口文件）
│   ├── models/
│   │   ├── __init__.py
│   │   ├── gctd.py             # GCTD 核心模型
│   │   └── other_arcs.py       # GNN 架构定义
│   └── utils/
│       ├── __init__.py
│       ├── args.py             # 命令行参数解析
│       ├── data_handling.py    # 数据加载和处理
│       ├── losses.py           # 损失函数定义
│       └── utils.py            # 工具函数
└── wandb/                       # W&B 日志目录（运行后生成）
```

---

## 文件功能详解

### 1. `src/train.py` - 主训练脚本

**功能**: 整个项目的入口文件，协调图压缩和 GNN 训练的完整流程。

**核心函数**:

#### `train(train_loader, gnn, gnn_opt, device, args)`
- 功能: 训练 GNN 一个 epoch
- 输入: 训练数据加载器、GNN 模型、优化器
- 输出: 训练损失和准确率

#### `eval(loader, gnn, device, args)`
- 功能: 在验证集/测试集上评估 GNN
- 装饰器: `@torch.no_grad()` (无梯度计算)
- 输出: 评估损失和准确率

#### `gnn_training(loaders, gnn, device, args)`
- 功能: GNN 完整训练流程
- 包含: Early stopping 和最佳模型保存
- 输出: 测试准确率、最佳验证准确率

#### `condensation(rec_loaders, device, gctd, norm_factor, args)`
- **核心函数**: 图压缩过程
- 优化目标: 最小化重构误差 ||A × G × A^T - 原始邻接矩阵||²
- 优化器: Adam
- Early stopping: 当误差变化 < atol 或连续 10 个 epoch 不改善时停止
- 输出: 压缩后的图、数据加载器、压缩时间

#### `experiment(rec_loaders, data, gnn, device, norm_factor, args)`
- 功能: 完整实验流程
  1. 图压缩 (condensation)
  2. 在压缩图上训练 GNN
  3. 在原始图上测试
- 输出: 测试准确率、验证准确率、压缩时间

#### `run(args)`
- 功能: 主运行函数
- 流程:
  1. 加载数据
  2. 创建 GNN 模型
  3. 创建数据加载器
  4. 执行实验
  5. 记录结果到 W&B

---

### 2. `src/models/gctd.py` - GCTD 核心模型

**功能**: 实现基于张量分解的图压缩核心算法。

**主类**: `GCTD(torch.nn.Module)`

#### 初始化参数
```python
self.N = args.N                    # 原始节点数
self.N_prime = int(N * reduction_rate)  # 压缩节点数
self.R = args.R                    # 张量切片数
self.factor = Embedding(N, N_prime)     # N × N' 因子矩阵
self.core = [Embedding(N_prime, N_prime) for _ in R]  # 核心张量
```

#### 核心方法

##### `forward(slice_idx, batch)`
- 功能: 重构邻接矩阵的指定边
- 计算: rec = A[batch[0]] @ G[slice_idx] @ A[batch[1]].T
- 用于: 训练时计算重构误差

##### `to_edge_index()`
- 功能: 将核心张量转换为压缩图的边索引
- 步骤:
  1. 对 R 个切片求平均
  2. 阈值化 (保留值 ≥ 0.05 的边)
  3. 转换为 edge_index 格式
  4. 确保无向性
- 输出: edge_index, edge_weight

##### `class_split_distribution()`
- 功能: 计算压缩图中各类别和数据集划分的节点分布
- 目标: 保持类别比例和 train/val/test 比例

##### `compute_supernode_info(candidate_nodes, supernode_y_count, supernode_mask_count)`
- 功能: 为超节点计算标签、数据划分和特征
- 策略:
  1. 优先选择数量少的类别（平衡类别分布）
  2. 优先选择数量少的数据划分（平衡 train/val/test）
  3. 特征向量 = 合并节点的特征平均值
- 输出: chosen_y, mask, avg_emb

##### `compute_assignments()`
- 功能: 将原始节点分配到超节点
- 两种策略:
  - **use_kmeans=0**: 基于 factor 矩阵的列（哪些节点权重 > 0）
  - **use_kmeans=1**: 使用 KMeans 聚类（推荐）
- 输出: 超节点特征、标签、数据划分

##### `to_data_obj()`
- 功能: 将训练好的 GCTD 模型转换为 PyG Data 对象
- 包含: x, y, edge_index, edge_weight, train/val/test_mask

##### `get_loaders(data)`
- 功能: 创建数据加载器
- 特点:
  - train_loader: 在**压缩图**上训练
  - val_loader, test_loader: 在**原始图**上验证/测试

---

### 3. `src/models/other_arcs.py` - GNN 架构

**功能**: 定义多种 GNN 模型架构供选择。

**支持的模型**:

#### `MyGCN(x_dim, hidden_dim, out_dim)`
- 结构: 2层 GCN
- 层: GCNConv → ReLU → Dropout → GCNConv
- 支持: 加权边 (edge_weight)

#### `MyGraphSAGE(in_channels, out_channels, hidden_channels, args)`
- 结构: 2层 GraphSAGE
- 层: SAGEConv → ReLU → Dropout → SAGEConv

#### `MyAPPNP(in_channels, hidden_channels, out_channels, K=10, alpha=0.1)`
- 结构: Linear → ReLU → Linear → APPNP 传播
- 参数: K 跳传播，alpha 重启概率

#### `MyChebyNet(in_channels, hidden_channels, out_channels, K)`
- 结构: 2层 Chebyshev 卷积
- 参数: K 为 Chebyshev 滤波器阶数

#### `MySGC(in_channels, out_channels, K)`
- 结构: 简化图卷积网络 (SGC)
- 特点: 去除非线性激活，K 跳聚合

---

### 4. `src/utils/data_handling.py` - 数据处理

**功能**: 处理多种图数据集的加载、预处理和增强。

**核心类和函数**:

#### `DataHandler(dataset)`
- 功能: 封装图数据，提供统一接口
- 属性:
  - feat_full, y_full: 完整的特征和标签
  - train_idx, val_idx, test_idx: 数据划分
  - adj_full, adj_train: 邻接矩阵
  - mask_list: 节点的数据集划分标记

#### `COODataset(Dataset)`
- 功能: PyTorch Dataset for COO 格式边数据
- 用途: 批量训练张量分解
- 格式: (row_idx, col_idx, value)

#### `load_graphsaint(data_dir, dataset_name)`
- 功能: 加载 GraphSAINT 格式数据
- 支持: Flickr, Reddit
- 文件: adj_full.npz, role.json, feats.npy, class_map.json

#### `prepare_data(data_dir, dataset_name)`
- 功能: 根据数据集类型自动加载
- Planetoid: Cora, Citeseer, Pubmed (自动下载)
- GraphSAINT: Ogbn-arxiv, Flickr, Reddit

#### `augment_graph_sparse(data, args, transductive)`
- 功能: 创建多视图图增强
- 方法:
  1. 原始图
  2. R-1 个增强图：dropout_edge + add_random_edge
- 目的: 增加鲁棒性，防止过拟合

#### `load_data(args)`
- **主数据加载函数**
- 流程:
  1. 加载原始数据
  2. 生成/加载增强视图（缓存到磁盘）
  3. 生成正负样本标签（1=真实边，0=负样本）
  4. 使用 gzip 压缩缓存
- 输出: data, multi_view, vals

---

### 5. `src/utils/utils.py` - 工具函数

**功能**: 提供常用的工具函数。

#### `set_seed(seed)`
- 功能: 设置所有随机种子
- 包括: numpy, random, torch, tensorly, CUDA
- 目的: 保证实验可复现

#### `load_configs(args)`
- 功能: 加载数据集特定配置
- 配置项:
  - x_dim: 特征维度
  - out_dim: 类别数
  - N: 节点数

#### `get_gnn(args)`
- 功能: 根据参数返回 GNN 模型
- 支持: gcn, sgc, appnp, sage, cheby

#### `get_loaders(multi_view, vals, args)`
- 功能: 为每个增强视图创建 DataLoader
- 用于: 训练张量分解

---

### 6. `src/utils/losses.py` - 损失函数

**功能**: 定义各种损失和误差度量函数。

#### `squared_diff(pred, true)`
- 功能: MSE 平方和 Σ(pred - true)²
- 用于: 张量重构误差

#### `tensor_squared(tensor)`
- 功能: 计算张量的 Frobenius 范数平方
- 用于: 归一化重构误差

#### 其他函数
- `frob_diff`: Frobenius 距离
- `rmse`: 均方根误差
- `running_frob`: 归一化 Frobenius 误差

---

### 7. `src/utils/args.py` - 参数解析

**功能**: 定义所有命令行参数。

**关键参数说明**:

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--dataset` | str | 必需 | 数据集名称 (cora, citeseer, pubmed, ogbn-arxiv, flickr, reddit) |
| `--reduction_rate` | float | 必需 | 压缩率 (0.1 = 保留 10% 节点) |
| `--R` | int | 5 | 张量切片数（增强视图数量） |
| `--rec_epochs` | int | 200 | 张量分解训练轮数 |
| `--gnn_epochs` | int | 600 | GNN 训练轮数 |
| `--lr_rec` | float | 0.001 | 张量分解学习率 |
| `--lr_gnn` | float | 0.001 | GNN 学习率 |
| `--gnn` | str | gcn | GNN 架构 |
| `--hidden_dim` | int | 256 | GNN 隐藏层维度 |
| `--bsz` | int | 1024 | 批量大小 |
| `--add_ratio` | float | 0.1 | 图增强：添加边比例 |
| `--drop_ratio` | float | 0.1 | 图增强：删除边比例 |
| `--use_kmeans` | int | 1 | 是否使用 KMeans 分配超节点 (1=是, 0=否) |
| `--atol` | float | 1e-7 | Early stopping 阈值 |
| `--weighted` | int | 1 | 是否使用边权重 (1=是, 0=否) |
| `--wd` | float | 0.001 | 权重衰减（张量分解） |
| `--wd_gnn` | float | 0.001 | 权重衰减（GNN） |
| `--gpu_id` | int | 0 | GPU 设备 ID |

---

### 8. `wandb_example.yml` - W&B 配置

**功能**: W&B 超参数搜索配置文件。

**配置内容**:
- **method**: bayes (贝叶斯优化) 或 grid (网格搜索)
- **metric**: val_acc (优化目标)
- **parameters**: 超参数搜索空间

**推荐配置**（来自配置文件）:
- **reduction_rate**: 0.013 (1.3%) - 适用于 Cora
- **rec_epochs**: 200
- **gnn_epochs**: 600
- **R**: 1-5 (搜索)
- **hidden_dim**: 256
- **atol**: 1e-6 (transductive) / 1e-7 (inductive)

---

## 依赖环境

### 必需库

```bash
python==3.11.5
dotmap==1.3.30
faiss==1.9.0
gdown==5.2.0
ogb==1.3.6
scikit-learn==1.6.1
scipy==1.13.1
tensorly==0.9.0
torch==2.1.2
torch-geometric==2.6.1
wandb==0.19.6
```

### 安装命令

```bash
pip install dotmap faiss-cpu tensorly torch torch-geometric ogb wandb scikit-learn scipy gdown
```

---

## 运行指南

### 1. 数据准备

**自动下载数据集** (运行时自动):
- Cora
- Citeseer
- Pubmed
- Ogbn-arxiv

**手动下载数据集**:
- **Flickr** 和 **Reddit**: 需要手动下载
  - 链接: https://drive.google.com/drive/folders/1zycmmDES39zVlbVCYs88JTJ1Wm5FbfLz
  - 或: https://pan.baidu.com/s/1SOb0SiSAXavwAcNqkttwcg (提取码: f1ao)
  - 解压到 `data/` 目录

### 2. 基本运行示例

#### Cora 数据集 (小规模)

```bash
export WANDB_MODE=offline  # 离线模式（不需要 W&B 账号）

python src/train.py \
  --dataset cora \
  --reduction_rate 0.5 \
  --gnn gcn \
  --rec_epochs 100 \
  --gnn_epochs 200 \
  --gpu_id 0 \
  --hidden_dim 256 \
  --lr_rec 0.01 \
  --lr_gnn 0.01 \
  --R 3 \
  --bsz 1024 \
  --add_ratio 0.1 \
  --drop_ratio 0.1 \
  --use_kmeans 1 \
  --atol 1e-6
```

#### Citeseer 数据集

```bash
python src/train.py \
  --dataset citeseer \
  --reduction_rate 0.3 \
  --gnn gcn \
  --rec_epochs 150 \
  --gnn_epochs 300 \
  --gpu_id 0 \
  --hidden_dim 256 \
  --lr_rec 0.001 \
  --lr_gnn 0.001 \
  --R 5 \
  --bsz 1024
```

#### Pubmed 数据集

```bash
python src/train.py \
  --dataset pubmed \
  --reduction_rate 0.2 \
  --gnn gcn \
  --rec_epochs 200 \
  --gnn_epochs 400 \
  --gpu_id 0 \
  --hidden_dim 256 \
  --lr_rec 0.001 \
  --lr_gnn 0.001 \
  --R 5 \
  --bsz 1024
```

### 3. 不同 GNN 架构

```bash
# GraphSAGE
python src/train.py --dataset cora --reduction_rate 0.5 --gnn sage ...

# APPNP
python src/train.py --dataset cora --reduction_rate 0.5 --gnn appnp ...

# SGC
python src/train.py --dataset cora --reduction_rate 0.5 --gnn sgc ...

# ChebyNet
python src/train.py --dataset cora --reduction_rate 0.5 --gnn cheby ...
```

### 4. 使用 W&B 超参数搜索

```bash
# 登录 W&B
wandb login

# 运行超参数搜索
wandb sweep wandb_example.yml

# 启动 agent
wandb agent <sweep_id>
```

### 5. CPU 模式运行

```bash
python src/train.py \
  --dataset cora \
  --reduction_rate 0.5 \
  --cuda False \
  ...
```

---

## 完整工作流程

### 阶段 1: 数据加载与增强

1. **加载原始图数据**
   - 节点特征、标签、边
   - train/val/test 划分

2. **生成多视图增强**
   - 原始图
   - R-1 个增强图（dropout edges + add random edges）

3. **生成训练数据**
   - 正样本：真实边 (label=1)
   - 负样本：采样负边 (label=0)

4. **缓存到磁盘**
   - 使用 gzip 压缩
   - 下次运行直接加载

### 阶段 2: 图压缩 (Condensation)

1. **初始化 GCTD 模型**
   - factor 矩阵 A: N × N'
   - 核心张量 G: N' × N' × R

2. **优化重构误差**
   ```
   minimize: ||A × G × A^T - 原始邻接矩阵||²
   optimizer: Adam
   ```

3. **Early stopping**
   - 条件 1: 误差变化 < atol
   - 条件 2: 连续 10 个 epoch 不改善

4. **超节点分配**
   - 方法 1 (use_kmeans=0): 基于 factor 权重
   - 方法 2 (use_kmeans=1): KMeans 聚类

5. **生成压缩图**
   - 计算边索引和边权重
   - 分配节点标签和特征
   - 保持类别和数据划分比例

### 阶段 3: GNN 训练与测试

1. **在压缩图上训练 GNN**
   - 数据: 压缩后的 N' 个节点
   - 训练集: 压缩后的训练节点

2. **在原始图上验证**
   - 数据: 原始的 N 个节点
   - 验证集: 原始验证节点

3. **在原始图上测试**
   - 数据: 原始的 N 个节点
   - 测试集: 原始测试节点

4. **记录结果**
   - 测试准确率
   - 压缩时间
   - 图密度等指标

---

## 输出结果

### 训练过程输出

```
epoch: 1, rec error: 2070.868896484375000
epoch: 2, rec error: 63.556941986083984
...
epoch: 20, rec error: 0.001974102575332
rec early stopping epoch 20
batch sizes 26,500,1000
condensation time (s): 16.930879763

training gnn
epoch 1 | gnn loss 1.935004 | acc 24.00 | val loss 1.877764 | val_acc 31.60
epoch 2 | gnn loss 1.487930 | acc 64.00 | val loss 2.062217 | val_acc 31.60
...
epoch 30 | gnn loss 0.970592 | acc 64.00 | val loss 3.753232 | val_acc 31.60
test loss 1.8715089559555054 | test acc 31.90
```

### W&B 记录指标

- **best_log_err**: 最佳重构误差
- **condensation_time**: 压缩时间（秒）
- **n_nodes**: 压缩后节点数
- **existing_edges**: 压缩图边数
- **graph_density**: 图密度
- **train_acc**: 训练准确率
- **val_acc**: 验证准确率
- **test_acc**: 测试准确率

---

## 重要注意事项

### 1. 压缩率选择

- **过小**（如 0.01-0.05）：
  - 优点: 压缩效果好，速度快
  - 缺点: 训练数据不足，性能可能下降

- **适中**（如 0.1-0.5）：
  - 平衡压缩效果和模型性能
  - 推荐用于实验

- **过大**（如 0.8-0.99）：
  - 压缩效果不明显
  - 失去压缩的意义

### 2. 超参数调优建议

- **小图** (Cora, Citeseer, Pubmed):
  - use_kmeans=1 效果更好
  - reduction_rate 可以较小 (0.1-0.3)
  - atol=1e-6

- **大图** (Flickr, Reddit):
  - use_kmeans=0 或 1 都可以
  - reduction_rate 建议较大 (0.3-0.5)
  - atol=1e-7

### 3. 训练时间估算

- **Cora** (2708 节点):
  - 压缩时间: ~20秒 (reduction_rate=0.5, rec_epochs=100)
  - GNN 训练: ~2分钟 (gnn_epochs=200)

- **Citeseer** (3327 节点):
  - 压缩时间: ~30秒
  - GNN 训练: ~3分钟

### 4. 内存使用

- 张量分解阶段内存较大
- 如果 OOM，尝试：
  - 减小 bsz
  - 减小 R
  - 减小 reduction_rate

---

## 常见问题

### Q1: 如何禁用 W&B？

```bash
export WANDB_MODE=offline
# 或在代码中使用离线模式
```

### Q2: 数据集下载失败怎么办？

手动下载数据集并放到 `data/` 目录，或检查网络连接。

### Q3: 训练很慢怎么办？

- 减少 rec_epochs 和 gnn_epochs
- 增大 bsz
- 使用 GPU（--gpu_id 0）

### Q4: 准确率很低怎么办？

- 增大 reduction_rate
- 增加训练轮数
- 调整学习率
- 尝试不同的 GNN 架构

### Q5: 如何保存压缩后的图？

代码会自动将压缩图保存在内存中，如需持久化，可修改 `gctd.py` 中的 `to_data_obj()` 方法。

---

## 性能基准参考

| 数据集 | 节点数 | 压缩率 | 测试准确率 | 压缩时间 |
|--------|--------|--------|------------|----------|
| Cora | 2,708 | 0.5 | ~70-75% | ~20s |
| Citeseer | 3,327 | 0.5 | ~65-70% | ~30s |
| Pubmed | 19,717 | 0.3 | ~75-80% | ~2min |

*注: 以上为估算值，实际结果取决于具体参数设置*

---

## 代码贡献与扩展

### 添加新的 GNN 架构

在 `src/models/other_arcs.py` 中添加新的模型类：

```python
class MyNewGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # 定义层

    def forward(self, x, edge_index, edge_weight, args):
        # 前向传播
        return x
```

然后在 `src/utils/utils.py` 的 `get_gnn()` 函数中注册。

### 添加新的数据集

在 `src/utils/data_handling.py` 中的 `prepare_data()` 函数添加加载逻辑。

---

## 项目亮点

1. **模块化设计**: 清晰的代码结构，易于扩展
2. **多数据集支持**: 支持 6+ 个常用图数据集
3. **多模型支持**: 支持 5 种 GNN 架构
4. **自动缓存**: 增强视图自动缓存，节省时间
5. **灵活配置**: 丰富的命令行参数和配置文件
6. **实验追踪**: 集成 W&B，方便超参数搜索

---

## 参考资料

- PyTorch Geometric: https://pytorch-geometric.readthedocs.io/
- W&B 文档: https://docs.wandb.ai/
- FAISS 文档: https://github.com/facebookresearch/faiss

---

## 联系方式

如有问题，请查阅代码注释或提交 Issue。

---

**报告生成日期**: 2025-12-17
**Python 版本**: 3.10+
**PyTorch 版本**: 2.1+
