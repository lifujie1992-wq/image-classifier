#!/usr/bin/env python3
"""
服装图片自动分类工具
- 不指定数量：自动检测最优款式数
- 指定数量：使用用户指定的数量
- 自动去重：基于文件名识别重复图片（如 IMG_3928.JPG 和 IMG_3928 2.JPG）
"""

import os
import shutil
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import kneighbors_graph
from collections import Counter, defaultdict
import argparse
import re


def get_image_base_name(filename):
    """
    从文件名提取基础名称，去除重复标记
    如：IMG_3928 2.JPG → IMG_3928.JPG
        IMG_3943 3.JPG → IMG_3943.JPG
    """
    # 匹配模式：IMG_数字 + 空格 + 数字 + 扩展名
    match = re.match(r'^(IMG_\d+)(\s+\d+)?(\.\w+)$', filename)
    if match:
        return match.group(1) + match.group(3)
    return filename


def deduplicate_images(image_paths):
    """
    去除重复图片，保留每个基础名称的第一个实例
    返回去重后的路径列表和重复统计信息
    """
    seen_bases = {}
    unique_paths = []
    duplicates = []

    for path in image_paths:
        base_name = get_image_base_name(path.name)
        if base_name not in seen_bases:
            seen_bases[base_name] = path
            unique_paths.append(path)
        else:
            duplicates.append((path, seen_bases[base_name]))

    print(f"  原始图片：{len(image_paths)} 张")
    print(f"  去重后：{len(unique_paths)} 张")
    print(f"  重复图片：{len(duplicates)} 张")

    return unique_paths, duplicates


def load_images_from_folder(folder_path, extensions=None):
    """从文件夹加载图片路径"""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif']

    folder = Path(folder_path)
    image_paths = []

    for ext in extensions:
        image_paths.extend(folder.glob(f'*{ext}'))
        image_paths.extend(folder.glob(f'*{ext.upper()}'))

    image_paths = sorted(list(set(image_paths)))
    print(f"找到 {len(image_paths)} 张图片")
    return image_paths


def extract_image_number(filename):
    """从文件名提取数字编号，支持 IMG_3847 或 123 格式"""
    # 优先匹配 IMG_数字 格式
    match = re.search(r'IMG[_\-]?(\d+)', filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    # 否则匹配任意连续数字（如 11.PNG, 123.jpg）
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else 0


def detect_screenshot(image_path):
    """
    检测是否是截图（如电商后台截图）

    截图特征：
    1. 宽高比 > 1.5（非常竖长）
    2. 白色背景占比 > 50%
    3. 分辨率较高（通常 > 1000px）

    商品图特征（非截图）：
    1. 宽高比在 1.0-1.8 之间
    2. 颜色丰富，白色占比低
    3. 可能是 PNG 透明背景或 JPG 压缩
    """
    img = Image.open(image_path)
    width, height = img.size
    aspect_ratio = height / width

    # 规则 1：过竖长的图片可能是截图
    if aspect_ratio <= 1.5:
        return False

    # 规则 2：小尺寸图片不可能是截图
    if width < 800 or height < 1200:
        return False

    img_np = np.array(img)
    if len(img_np.shape) == 3:
        brightness = np.mean(img_np, axis=2)
        # 检查是否有透明通道（PNG 商品图常见）
        if img_np.shape[2] == 4:
            alpha = img_np[:, :, 3]
            transparent_ratio = np.sum(alpha < 50) / alpha.size
            if transparent_ratio > 0.1:
                return False  # 有透明背景，是商品图
    else:
        brightness = img_np

    # 规则 3：白色背景占比
    white_ratio = np.sum(brightness > 220) / brightness.size

    # 截图判定：非常竖长 + 白色背景占比高
    is_screenshot = (aspect_ratio > 1.5 and white_ratio > 0.5)
    return is_screenshot


from ultralytics import YOLO

# --- YOLO 主体检测配置 ---
DEFAULT_DETECTOR = 'yolov8n.pt'
DEFAULT_PADDING = 0.05

# 加载YOLO模型（全局单例）
_yolo_model = None

def get_yolo_model():
    """获取YOLO模型（懒加载）"""
    global _yolo_model
    if _yolo_model is None:
        print(f"加载YOLO检测模型 ({DEFAULT_DETECTOR})...")
        _yolo_model = YOLO(DEFAULT_DETECTOR)
    return _yolo_model


def detect_concat_image(image_path):
    """
    检测是否是拼接图（包含多个不连续区域）

    拼接图特征：
    1. 宽高比异常（很宽或很高）
    2. 包含明显的边界/分割线
    3. 多个检测框且分布分散
    """
    detector = get_yolo_model()
    results = detector(image_path, verbose=False)
    img = Image.open(image_path).convert('RGB')
    w, h = img.size

    # 收集所有检测框
    boxes = []
    for r in results:
        for box in r.boxes:
            if r.names[int(box.cls)] == 'person' and float(box.conf) > 0.5:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append((x1, y1, x2, y2))

    if len(boxes) < 2:
        return False  # 单个人物，不是拼接图

    # 计算检测框的分散度
    centers = [((x1+x2)/2, (y1+y2)/2) for x1, y1, x2, y2 in boxes]
    if len(centers) >= 2:
        # 计算中心点之间的最大距离
        max_dist = 0
        for i in range(len(centers)):
            for j in range(i+1, len(centers)):
                dist = ((centers[i][0] - centers[j][0])**2 +
                       (centers[i][1] - centers[j][1])**2)**0.5
                max_dist = max(max_dist, dist)

        # 如果检测框分散且图片较宽，认为是拼接图
        img_diag = (w**2 + h**2)**0.5
        if max_dist > img_diag * 0.4:  # 检测框分散度超过40%
            return True

    return False


def get_subject_crop(image_path, padding=DEFAULT_PADDING, is_concat=False):
    """
    使用YOLO检测并裁剪主体

    Args:
        image_path: 图片路径
        padding: 裁剪边距
        is_concat: 是否是拼接图（如果是，只保留中心区域）

    Returns:
        (裁剪后的图片, 是否检测到主体, 检测置信度)
    """
    detector = get_yolo_model()
    results = detector(image_path, verbose=False)
    img = Image.open(image_path).convert('RGB')
    w, h = img.size

    # 寻找最佳检测框
    best_box = None
    best_conf = 0.0
    best_score = 0.0

    for r in results:
        for box in r.boxes:
            cls_name = r.names[int(box.cls)]
            conf = float(box.conf)

            # 优先检测衣服类（如果模型支持）
            if cls_name in ['clothes', 'dress', 'shirt', 'jacket', 'coat']:
                if conf > best_conf:
                    best_box = box
                    best_conf = conf
            # 其次检测人物
            elif cls_name == 'person' and best_box is None:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                box_w, box_h = x2 - x1, y2 - y1
                box_area = box_w * box_h
                img_area = w * h

                # 计算检测框的中心度（距离图片中心越近越好）
                box_center_x = (x1 + x2) / 2
                box_center_y = (y1 + y2) / 2
                img_center_x, img_center_y = w / 2, h / 2
                center_dist = ((box_center_x - img_center_x) ** 2 +
                              (box_center_y - img_center_y) ** 2) ** 0.5
                max_dist = (img_center_x ** 2 + img_center_y ** 2) ** 0.5
                center_score = 1 - (center_dist / max_dist)

                # 对于拼接图：优先选择中心区域的人物
                if is_concat:
                    # 中心度权重更高
                    score = conf * 0.4 + center_score * 0.6
                else:
                    # 正常图片：置信度权重更高
                    score = conf * 0.7 + center_score * 0.3

                if score > best_score:
                    best_box = box
                    best_conf = conf
                    best_score = score

    if best_box:
        x1, y1, x2, y2 = best_box.xyxy[0].tolist()
        pad_w = (x2 - x1) * padding
        pad_h = (y2 - y1) * padding

        cropped = img.crop((
            max(0, x1 - pad_w),
            max(0, y1 - pad_h),
            min(w, x2 + pad_w),
            min(h, y2 + pad_h)
        ))
        return cropped, True, best_conf

    # 未检测到主体，返回中心裁剪区域
    if is_concat:
        # 拼接图：只取中心50%区域
        margin_x = w * 0.25
        margin_y = h * 0.25
        center_crop = img.crop((margin_x, margin_y, w - margin_x, h - margin_y))
        return center_crop, False, 0.0

    return img, False, 0.0


def extract_clip_features(image_paths, model_name='ViT-B/32', use_yolo_crop=True):
    """
    使用 CLIP 模型提取图片特征向量

    Args:
        image_paths: 图片路径列表
        model_name: CLIP模型名称
        use_yolo_crop: 是否使用YOLO裁剪主体（过滤干扰）
    """
    import open_clip
    import torch

    print(f"加载 CLIP 模型 ({model_name})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, device=device, pretrained='openai'
    )

    print(f"提取图片特征...{'(使用YOLO主体裁剪，智能检测拼接图)' if use_yolo_crop else '(原图)'}")
    embeddings = []
    valid_paths = []
    subject_flags = []  # 是否检测到主体

    for i, img_path in enumerate(image_paths):
        try:
            # 使用YOLO裁剪主体（过滤UI文字等干扰）
            if use_yolo_crop:
                # 检测是否是拼接图
                is_concat = detect_concat_image(img_path)
                if is_concat:
                    print(f"    检测到拼接图: {img_path.name}")
                subject_img, is_subject, conf = get_subject_crop(img_path, is_concat=is_concat)
            else:
                subject_img = Image.open(img_path).convert('RGB')
                is_subject = False

            image_input = preprocess(subject_img).unsqueeze(0).to(device)
            with torch.no_grad():
                feature = model.encode_image(image_input)
                feature = feature / feature.norm(dim=-1, keepdim=True)
            embeddings.append(feature.cpu().numpy().flatten())
            valid_paths.append(img_path)
            subject_flags.append(is_subject)
            if (i + 1) % 10 == 0 or (i + 1) == len(image_paths):
                print(f"  已处理 {i + 1}/{len(image_paths)} 张")
        except Exception as e:
            print(f"  跳过 {img_path.name}: {e}")

    embeddings = np.array(embeddings)
    print(f"成功提取 {len(valid_paths)} 张图片的特征")
    return embeddings, valid_paths, subject_flags


def find_optimal_clusters(embeddings, max_clusters=10, target_range=(5, 7), target_weight=0.35):
    """
    自动寻找最优聚类数量

    参数:
        embeddings: 图片特征向量
        max_clusters: 最大尝试聚类数 (默认：10)
        target_range: 期望的聚类数量范围 (默认：(3,4))
        target_weight: 目标范围的额外权重 (默认：0.30)

    策略：
        1. 找增益最大的 k
        2. 使用肘部法则检测显著下降点
        3. 优先在目标范围内找最优，然后再与全局最优比较
        4. 对目标范围内的 k 值给予额外奖励，使其更贴近实际值
    """
    results = []

    print("尝试不同聚类数量的效果：")
    print("-" * 95)
    print(f"{'款式数':<8} {'轮廓系数':<12} {'惯性':<12} {'轮廓增益':<10} {'惯性增益':<10} {'推荐分':<10} {'目标奖励':<8}")
    print("-" * 95)

    # 收集数据
    for k in range(2, min(max_clusters + 1, len(embeddings))):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

        silhouette = silhouette_score(embeddings, labels, metric='cosine')
        inertia = kmeans.inertia_

        results.append({
            'k': k,
            'silhouette': silhouette,
            'inertia': inertia,
            'labels': labels,
        })

    # 计算增益
    for i in range(len(results)):
        if i == 0:
            results[i]['sil_gain'] = 0
            results[i]['inertia_gain'] = 0
        else:
            results[i]['sil_gain'] = results[i]['silhouette'] - results[i-1]['silhouette']
            results[i]['inertia_gain'] = (results[i-1]['inertia'] - results[i]['inertia']) / results[i-1]['inertia']

    # 找最大增益的 k
    max_gain_k = max(results[1:], key=lambda x: x['sil_gain'])['k']

    # 检查最大增益 k 后面是否有显著下降
    elbow_k = None
    for i in range(max_gain_k - 1, len(results)):
        idx = i  # results 索引从 0 开始，k=2 对应索引 0
        if idx + 1 < len(results):
            curr_gain = results[idx]['sil_gain']
            next_gain = results[idx + 1]['sil_gain']

            # 如果下一个增益显著下降（<50% 或负数）
            if curr_gain > 0.03 and next_gain < curr_gain * 0.5:
                elbow_k = results[idx]['k']
                break

    # 如果没有检测到肘部，使用最大增益的 k
    if elbow_k is None:
        elbow_k = max_gain_k

    # 【新增】在目标范围内找最佳 k（优先考虑）
    target_best = None
    target_best_score = -999
    for i, r in enumerate(results):
        if target_range[0] <= r['k'] <= target_range[1]:
            # 目标范围内：只考虑轮廓系数 + 简洁性
            score = r['silhouette']
            if r['k'] <= 4:
                score += 0.05
            if score > target_best_score:
                target_best_score = score
                target_best = r

    # 计算推荐分
    best_score = -999
    best_result = None

    for i, r in enumerate(results):
        sil_gain = r['sil_gain']
        target_bonus = 0.0

        # 基础分：轮廓系数
        score = r['silhouette']

        # 肘部奖励：如果是检测到的肘部 k，额外奖励 0.25
        if r['k'] == elbow_k:
            score += 0.25

        # 目标范围奖励：在 target_range 范围内的 k 给予额外奖励
        if target_range[0] <= r['k'] <= target_range[1]:
            target_bonus = target_weight
            score += target_bonus

        # 简洁性：4 个以内额外奖励
        if r['k'] <= 4:
            score += 0.08
        elif r['k'] <= 5:
            score += 0.04

        marker = ""
        if score > best_score:
            best_score = score
            best_result = r
            if r['k'] == elbow_k:
                marker = " <- 推荐 (肘部)"
            else:
                marker = " <- 推荐"
        elif r['k'] == best_result['k']:
            marker = " <- 并列"

        print(f"{r['k']:<8} {r['silhouette']:<12.3f} {r['inertia']:<12.1f} {sil_gain:<10.3f} {r['inertia_gain']:<10.3f} {score:<10.3f} {target_bonus:<8.3f}{marker}")

    print("-" * 95)

    if best_result:
        print(f"\n推荐：{best_result['k']} 个款式 (综合评分：{best_score:.3f})")
        print(f"最大增益 k={max_gain_k}, 检测到肘部：k={elbow_k}")
        if target_best:
            print(f"目标范围内最佳：k={target_best['k']} (评分：{target_best_score:.3f})")
        print(f"目标范围：{target_range[0]}-{target_range[1]} 组 (权重：{target_weight})")
        print(f"评分说明：轮廓系数 + 肘部奖励 (+0.25) + 目标范围奖励 (+{target_weight:.2f}) + 简洁性")
        return best_result['labels'], best_result['k'], best_result['silhouette']

    return results[0]['labels'], results[0]['k'], results[0]['silhouette']


def get_cluster_number_range(product_paths, product_labels, target_label):
    """获取某个聚类的编号范围"""
    numbers = [extract_image_number(path.name) for path, label in zip(product_paths, product_labels) if int(label) == target_label]
    return min(numbers), max(numbers)


def assign_screenshots_to_clusters(products, product_labels, screenshots):
    """分配截图到款式（基于文件名编号邻近原则）"""
    print("分配截图到对应的款式...")
    unique_labels = sorted(set(int(l) for l in product_labels))
    cluster_ranges = {}

    for label in unique_labels:
        min_num, max_num = get_cluster_number_range(products, product_labels, label)
        cluster_ranges[label] = (min_num, max_num)
        print(f"  款式{label + 1}: 编号范围 {min_num} - {max_num}")

    screenshot_by_label = defaultdict(list)
    for ss_path in sorted(screenshots, key=lambda p: extract_image_number(p.name)):
        ss_num = extract_image_number(ss_path.name)
        best_label = -1
        min_distance = float('inf')

        for label, (min_num, max_num) in cluster_ranges.items():
            if ss_num > max_num:
                distance = ss_num - max_num
                if distance < min_distance:
                    min_distance = distance
                    best_label = label
            elif min_num <= ss_num <= max_num:
                best_label = label
                min_distance = 0
                break

        if best_label == -1:
            for label, (min_num, max_num) in cluster_ranges.items():
                distance = min_num - ss_num
                if distance < min_distance:
                    min_distance = distance
                    best_label = label

        screenshot_by_label[best_label].append(ss_path)
        print(f"  {ss_path.name} -> 款式{best_label + 1} (距离{min_distance})")

    return screenshot_by_label
