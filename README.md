# 服装图片自动分类工具

自动将服装商品图片按款式分类整理，支持商品图 + 价格截图 + 尺码截图混合分类。

## 功能特点

- ✅ 自动识别商品图和截图（价格/尺码）
- ✅ 使用 CLIP 模型提取图像特征
- ✅ 智能聚类同款衣服
- ✅ 自动分配截图到对应款式
- ✅ **支持自动检测款式数量**

## 使用方法

### 方式 1：自动检测款式数量（推荐）

```bash
cd ~/image_classifier
source venv/bin/activate
python classify_images.py ~/Downloads/商品图
```

程序会尝试 2-10 个不同聚类数量，显示每个的轮廓系数，并推荐最优值。

### 方式 2：手动指定款式数量

```bash
# 指定分成 4 个款式
python classify_images.py ~/Downloads/商品图 -k 4

# 指定输出文件夹
python classify_images.py ~/Downloads/商品图 -o ~/Desktop/分类结果 -k 4
```

### 参数说明

| 参数 | 说明 |
|------|------|
| `input_folder` | 输入文件夹路径（必填） |
| `-k, --clusters` | 款式数量（不指定则自动检测） |
| `-o, --output` | 输出文件夹路径（默认：输入文件夹下的 classified 子文件夹） |
| `--max-clusters` | 自动检测时最大尝试数（默认：10） |

## 输出结果

```
classified/
├── 款式_01_共 9 张/
│   ├── 商品图 1.JPG
│   ├── 商品图 2.JPG
│   ├── 截图 - 价格.PNG
│   └── 截图 - 尺码.PNG
├── 款式_02_共 5 张/
└── ...
```

## 技术参数

- **特征提取**: OpenAI CLIP (ViT-B/32)
- **聚类算法**: KMeans
- **截图识别**: 基于长宽比和颜色分析
- **截图分配**: 基于文件名编号邻近原则
- **最优聚类**: 使用轮廓系数评估

## 常见问题

### Q: 自动检测的款式数量不对怎么办？
A: 使用 `-k` 参数手动指定，例如 `python classify_images.py ~/Downloads/商品图 -k 4`

### Q: 轮廓系数是什么？
A: 评估聚类质量的指标，范围 -1 到 1，越接近 1 越好，>0.5 表示聚类合理。

### Q: 运行很慢怎么办？
A: 首次运行需要下载 CLIP 模型（约 300MB），后续会使用缓存。

## 依赖

- Python 3.8+
- torch
- open-clip-torch
- scikit-learn
- Pillow

## 许可证

MIT License
