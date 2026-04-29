#!/usr/bin/env python3
"""
服装图片自动分类工具（重构版）

重构目标：
1. 保留原脚本的核心业务思路：YOLO 主体裁剪 + CLIP 特征 + 编号连续性聚类
2. 修复主流程结构混乱、不可达代码、变量未定义等问题
3. 不覆盖原文件，输出到新脚本

主要策略：
- 支持常见图片格式加载
- 基于文件名做轻量去重（处理 IMG_3928.JPG / IMG_3928 2.JPG 之类副本）
- 使用 YOLO 检测人物/服装主体，尽量减少背景干扰
- 使用 CLIP 提取视觉特征
- 对“商品图候选”做聚类：综合视觉特征 + 文件名编号连续性
- 对“截图/非商品图候选”按与聚类中心的视觉相似度分配；低置信度则单独归档
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from ultralytics import YOLO


# -----------------------------
# 全局配置
# -----------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
DEFAULT_DETECTOR = "yolov8n.pt"
DEFAULT_PADDING = 0.05
DEFAULT_SIMILARITY_THRESHOLD = 0.50
DEFAULT_CONFIDENCE_MARGIN = 0.10

_yolo_model = None


# -----------------------------
# 基础工具函数
# -----------------------------
def get_yolo_model():
    """懒加载 YOLO 模型。"""
    global _yolo_model
    if _yolo_model is None:
        print(f"加载 YOLO 检测模型 ({DEFAULT_DETECTOR})...")
        _yolo_model = YOLO(DEFAULT_DETECTOR)
    return _yolo_model


def get_image_base_name(filename: str) -> str:
    """
    从文件名提取基础名称，去除常见重复副本标记。

    示例：
        IMG_3928 2.JPG -> IMG_3928.JPG
        IMG_3943 3.JPG -> IMG_3943.JPG
    """
    match = re.match(r"^(IMG_\d+)(\s+\d+)?(\.\w+)$", filename, re.IGNORECASE)
    if match:
        return match.group(1) + match.group(3)
    return filename


def load_images_from_folder(folder_path: str | Path, extensions: Optional[Iterable[str]] = None) -> List[Path]:
    """从文件夹中读取图片路径。"""
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"输入文件夹不存在：{folder}")

    ext_set = {e.lower() for e in (extensions or SUPPORTED_EXTENSIONS)}
    image_paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ext_set]
    image_paths = sorted(set(image_paths))
    print(f"找到 {len(image_paths)} 张图片")
    return image_paths


def deduplicate_paths(image_paths: Sequence[Path]) -> Tuple[List[Path], List[Tuple[Path, Path]]]:
    """按文件名基名做轻量去重。"""
    seen_bases: Dict[str, Path] = {}
    unique_paths: List[Path] = []
    duplicates: List[Tuple[Path, Path]] = []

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


def extract_image_number(filename: str) -> int:
    """从文件名提取数字编号，优先匹配 IMG_xxxx，其次匹配任意数字。"""
    match = re.search(r"IMG[_\-]?(\d+)", filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)", filename)
    return int(match.group(1)) if match else 0


# -----------------------------
# 图片类型与主体处理
# -----------------------------
def detect_screenshot(image_path: Path) -> bool:
    """
    规则法判断是否更像截图而不是商品图。

    经验规则：
    - 竖长明显
    - 尺寸偏大
    - 白底占比较高
    - 透明背景则更偏向商品图素材
    """
    img = Image.open(image_path)
    width, height = img.size
    if width == 0:
        return False

    aspect_ratio = height / width
    if aspect_ratio <= 1.5:
        return False
    if width < 800 or height < 1200:
        return False

    img_np = np.array(img)
    if len(img_np.shape) == 3:
        brightness = np.mean(img_np[:, :, :3], axis=2)
        if img_np.shape[2] == 4:
            alpha = img_np[:, :, 3]
            transparent_ratio = np.sum(alpha < 50) / alpha.size
            if transparent_ratio > 0.10:
                return False
    else:
        brightness = img_np

    white_ratio = np.sum(brightness > 220) / brightness.size
    return aspect_ratio > 1.5 and white_ratio > 0.5


def detect_concat_image(image_path: Path) -> bool:
    """检测是否是多人/多主体分散的拼接图。"""
    detector = get_yolo_model()
    results = detector(str(image_path), verbose=False)
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    boxes = []
    for r in results:
        for box in r.boxes:
            if r.names[int(box.cls)] == "person" and float(box.conf) > 0.5:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append((x1, y1, x2, y2))

    if len(boxes) < 2:
        return False

    centers = [((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in boxes]
    max_dist = 0.0
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dist = ((centers[i][0] - centers[j][0]) ** 2 + (centers[i][1] - centers[j][1]) ** 2) ** 0.5
            max_dist = max(max_dist, dist)

    img_diag = (w ** 2 + h ** 2) ** 0.5
    return max_dist > img_diag * 0.4


def get_subject_crop(image_path: Path, padding: float = DEFAULT_PADDING, is_concat: bool = False):
    """使用 YOLO 检测主体并裁剪。"""
    detector = get_yolo_model()
    results = detector(str(image_path), verbose=False)
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    best_box = None
    best_conf = 0.0
    best_score = 0.0

    for r in results:
        for box in r.boxes:
            cls_name = r.names[int(box.cls)]
            conf = float(box.conf)

            if cls_name in ["clothes", "dress", "shirt", "jacket", "coat"]:
                if conf > best_conf:
                    best_box = box
                    best_conf = conf
            elif cls_name == "person":
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                box_center_x = (x1 + x2) / 2
                box_center_y = (y1 + y2) / 2
                img_center_x, img_center_y = w / 2, h / 2
                center_dist = ((box_center_x - img_center_x) ** 2 + (box_center_y - img_center_y) ** 2) ** 0.5
                max_dist = (img_center_x ** 2 + img_center_y ** 2) ** 0.5 or 1.0
                center_score = 1 - (center_dist / max_dist)

                score = conf * (0.4 if is_concat else 0.7) + center_score * (0.6 if is_concat else 0.3)
                if score > best_score:
                    best_box = box
                    best_conf = conf
                    best_score = score

    if best_box is not None:
        x1, y1, x2, y2 = best_box.xyxy[0].tolist()
        pad_w = (x2 - x1) * padding
        pad_h = (y2 - y1) * padding
        cropped = img.crop((
            max(0, x1 - pad_w),
            max(0, y1 - pad_h),
            min(w, x2 + pad_w),
            min(h, y2 + pad_h),
        ))
        return cropped, True, best_conf

    if is_concat:
        margin_x = w * 0.25
        margin_y = h * 0.25
        center_crop = img.crop((margin_x, margin_y, w - margin_x, h - margin_y))
        return center_crop, False, 0.0

    return img, False, 0.0


def classify_image_role(path: Path, detected_subject: bool) -> str:
    """
    将图片粗分为商品图候选 / 截图候选。

    规则：
    - 透明 PNG 或检测到主体，更像商品图
    - 命中截图规则，更像截图/详情页/后台图
    - 其余默认放商品图候选，避免误伤主图
    """
    suffix = path.suffix.lower()

    if suffix == ".png":
        try:
            img = Image.open(path)
            if img.mode == "RGBA":
                alpha = np.array(img)[:, :, 3]
                transparent_ratio = np.sum(alpha < 250) / alpha.size
                if transparent_ratio > 0.05:
                    return "product"
        except Exception:
            pass

    if detected_subject:
        return "product"

    try:
        if detect_screenshot(path):
            return "screenshot"
    except Exception:
        pass

    return "product"


# -----------------------------
# 特征提取
# -----------------------------
def extract_clip_features(image_paths: Sequence[Path], model_name: str = "ViT-B/32", use_yolo_crop: bool = True):
    """提取图片 CLIP 特征。"""
    import open_clip
    import torch

    print(f"加载 CLIP 模型 ({model_name})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, device=device, pretrained="openai")

    print(f"提取图片特征...{'(使用YOLO主体裁剪)' if use_yolo_crop else '(原图)'}")
    embeddings = []
    valid_paths = []
    subject_flags = []
    concat_flags = []

    for i, img_path in enumerate(image_paths):
        try:
            if use_yolo_crop:
                is_concat = detect_concat_image(img_path)
                if is_concat:
                    print(f"    检测到拼接图: {img_path.name}")
                subject_img, is_subject, _ = get_subject_crop(img_path, is_concat=is_concat)
            else:
                subject_img = Image.open(img_path).convert("RGB")
                is_subject = False
                is_concat = False

            image_input = preprocess(subject_img).unsqueeze(0).to(device)
            with torch.no_grad():
                feature = model.encode_image(image_input)
                feature = feature / feature.norm(dim=-1, keepdim=True)

            embeddings.append(feature.cpu().numpy().flatten())
            valid_paths.append(img_path)
            subject_flags.append(is_subject)
            concat_flags.append(is_concat)

            if (i + 1) % 10 == 0 or (i + 1) == len(image_paths):
                print(f"  已处理 {i + 1}/{len(image_paths)} 张")
        except Exception as e:
            print(f"  跳过 {img_path.name}: {e}")

    embeddings = np.array(embeddings)
    print(f"成功提取 {len(valid_paths)} 张图片的特征")
    return embeddings, valid_paths, subject_flags, concat_flags


# -----------------------------
# 聚类与修正
# -----------------------------
def calculate_continuity_score(labels: Sequence[int], nums: Sequence[int]) -> float:
    """计算编号连续性得分。"""
    unique_labels = sorted(set(labels))
    if not unique_labels:
        return 0.0

    score = 0.0
    for label in unique_labels:
        label_nums = sorted([nums[i] for i, l in enumerate(labels) if l == label])
        if len(label_nums) > 1:
            gaps = np.diff(label_nums)
            score += sum(1 / (1 + g) for g in gaps) / len(label_nums)
    return score / len(unique_labels)


def reorder_labels_by_number(labels: Sequence[int], nums: Sequence[int]) -> np.ndarray:
    """按聚类内平均编号重排标签，使输出更符合编号顺序。"""
    label_avg = {}
    for label in set(labels):
        label_nums = [nums[i] for i, l in enumerate(labels) if l == label]
        label_avg[label] = np.mean(label_nums)

    sorted_labels = sorted(label_avg.items(), key=lambda x: x[1])
    mapping = {old: new for new, (old, _) in enumerate(sorted_labels)}
    return np.array([mapping[l] for l in labels])


def fix_boundary_disputes(labels: Sequence[int], paths: Sequence[Path], embeddings: np.ndarray) -> np.ndarray:
    """
    修正边界争议：利用编号顺序和视觉相似度做轻量后处理。
    """
    nums = [extract_image_number(p.name) for p in paths]
    labels = list(labels)

    for label in sorted(set(labels)):
        label_indices = [i for i, l in enumerate(labels) if l == label]
        label_nums = [nums[i] for i in label_indices]
        if len(label_nums) < 2:
            continue

        min_num, max_num = min(label_nums), max(label_nums)
        for i, (num, lbl) in enumerate(zip(nums, labels)):
            if lbl != label and min_num <= num <= max_num:
                labels[i] = label

    sorted_indices = sorted(range(len(nums)), key=lambda i: nums[i])
    for i in range(len(sorted_indices) - 1):
        idx1, idx2 = sorted_indices[i], sorted_indices[i + 1]
        num1, num2 = nums[idx1], nums[idx2]
        if num2 - num1 <= 2 and labels[idx1] != labels[idx2]:
            sim = float(np.dot(embeddings[idx1], embeddings[idx2]) / (
                np.linalg.norm(embeddings[idx1]) * np.linalg.norm(embeddings[idx2])
            ))
            if sim > 0.85:
                labels[idx2] = labels[idx1]

    return np.array(labels)


def maybe_split_large_clusters(
    labels: Sequence[int],
    paths: Sequence[Path],
    embeddings: np.ndarray,
    min_split_size: int = 5,
    large_cluster_factor: float = 1.5,
    weak_gap_ratio: float = 1.0,
    visual_threshold: float = 0.075,
    local_jump_threshold: float = 0.11,
):
    """
    对明显偏大的组做二次拆分（v3：偏重组内突变检测）。

    平衡模式：
    - 组足够大才检查
    - 编号断点弱也允许，但视觉突变要明显
    - 同时看“左右段均值差异” + “边界局部跳变”
    """
    labels = np.array(labels, dtype=int)
    unique_labels = sorted(set(labels))
    if len(unique_labels) <= 1:
        return labels

    cluster_sizes = [np.sum(labels == label) for label in unique_labels]
    median_size = float(np.median(cluster_sizes)) if cluster_sizes else 0.0
    next_label = max(unique_labels) + 1 if unique_labels else 0

    for label in unique_labels:
        indices = [i for i, l in enumerate(labels) if l == label]
        cluster_size = len(indices)
        if cluster_size < max(min_split_size * 2, 10):
            continue
        if median_size > 0 and cluster_size < median_size * large_cluster_factor:
            continue

        sorted_cluster = sorted(indices, key=lambda i: extract_image_number(paths[i].name))
        sorted_nums = np.array([extract_image_number(paths[i].name) for i in sorted_cluster])
        sorted_embs = embeddings[sorted_cluster]
        gaps = np.diff(sorted_nums)
        if len(gaps) == 0:
            continue

        gap_base = max(1.0, float(np.median(gaps)))
        best_split_pos = None
        best_split_score = -1.0

        for pos in range(1, cluster_size):
            left_size = pos
            right_size = cluster_size - pos
            if left_size < min_split_size or right_size < min_split_size:
                continue

            gap = sorted_nums[pos] - sorted_nums[pos - 1]
            gap_score = gap / gap_base
            if gap_score < weak_gap_ratio:
                continue

            left_center = np.mean(sorted_embs[:pos], axis=0)
            right_center = np.mean(sorted_embs[pos:], axis=0)
            visual_similarity = float(np.dot(left_center, right_center) / (
                np.linalg.norm(left_center) * np.linalg.norm(right_center)
            ))
            visual_distance = 1.0 - visual_similarity

            pair_similarity = float(np.dot(sorted_embs[pos - 1], sorted_embs[pos]) / (
                np.linalg.norm(sorted_embs[pos - 1]) * np.linalg.norm(sorted_embs[pos])
            ))
            local_jump = 1.0 - pair_similarity

            left_nums = sorted_nums[:pos]
            right_nums = sorted_nums[pos:]
            left_span = max(1, left_nums[-1] - left_nums[0] + 1)
            right_span = max(1, right_nums[-1] - right_nums[0] + 1)
            left_density = left_size / left_span
            right_density = right_size / right_span
            density_score = min(left_density, right_density)

            visual_ok = visual_distance >= visual_threshold
            jump_ok = local_jump >= local_jump_threshold
            if not (visual_ok or jump_ok):
                continue

            split_score = (
                gap_score * 0.25 +
                visual_distance * 2.4 +
                local_jump * 2.8 +
                density_score * 0.20
            )
            if split_score > best_split_score:
                best_split_score = split_score
                best_split_pos = pos

        if best_split_pos is not None:
            left_nums = sorted_nums[:best_split_pos]
            right_nums = sorted_nums[best_split_pos:]
            right_indices = sorted_cluster[best_split_pos:]
            print(
                f"  二次拆分：款式{label + 1} -> "
                f"{left_nums[0]}-{left_nums[-1]} / {right_nums[0]}-{right_nums[-1]}"
            )
            for idx in right_indices:
                labels[idx] = next_label
            next_label += 1

    nums = [extract_image_number(p.name) for p in paths]
    labels = reorder_labels_by_number(labels, nums)
    return labels



def cluster_with_number_constraint(product_paths: Sequence[Path], product_embeddings: np.ndarray, min_cluster_size: int = 5):
    """
    聚类：综合视觉特征与编号连续性，并对偏大组做二次拆分。
    """
    n_samples = len(product_paths)
    if n_samples == 0:
        raise ValueError("没有可用于聚类的商品图")
    if n_samples < min_cluster_size * 2:
        return np.array([0] * n_samples), 1

    nums = np.array([extract_image_number(p.name) for p in product_paths])
    sorted_indices = np.argsort(nums)
    sorted_nums = nums[sorted_indices]
    num_gaps = np.diff(sorted_nums)
    gap_threshold = max(5, np.median(num_gaps)) if len(num_gaps) else 5

    max_k = max(2, min(15, n_samples // min_cluster_size))
    best_labels = None
    best_score = -1.0
    best_k = 2

    print("尝试不同聚类数量...")
    print("-" * 60)
    print(f"{'k':<5} {'轮廓系数':<12} {'编号连续性':<12} {'综合评分':<12} {'备注':<10}")
    print("-" * 60)

    for k in range(2, max_k + 1):
        connectivity = np.zeros((n_samples, n_samples), dtype=bool)
        for i in range(n_samples - 1):
            if num_gaps[i] <= gap_threshold:
                idx1, idx2 = sorted_indices[i], sorted_indices[i + 1]
                connectivity[idx1, idx2] = True
                connectivity[idx2, idx1] = True

        agg = AgglomerativeClustering(n_clusters=k, connectivity=connectivity, linkage="ward")
        labels = agg.fit_predict(product_embeddings)

        try:
            silhouette = silhouette_score(product_embeddings, labels, metric="cosine")
        except Exception:
            silhouette = 0.0

        continuity_score = calculate_continuity_score(labels, nums)
        combined_score = silhouette * 0.6 + continuity_score * 0.4

        if k <= 6:
            combined_score += 0.05
        elif k <= 8:
            combined_score += 0.02

        marker = ""
        if combined_score > best_score:
            best_score = combined_score
            best_labels = labels
            best_k = k
            marker = "← 推荐"

        print(f"{k:<5} {silhouette:<12.3f} {continuity_score:<12.3f} {combined_score:<12.3f} {marker:<10}")

    print("-" * 60)
    print(f"最佳聚类数: {best_k} (评分: {best_score:.3f})")

    best_labels = reorder_labels_by_number(best_labels, nums)
    best_labels = fix_boundary_disputes(best_labels, product_paths, product_embeddings)
    before_unique = len(set(best_labels))
    best_labels = maybe_split_large_clusters(best_labels, product_paths, product_embeddings, min_split_size=min_cluster_size)
    after_unique = len(set(best_labels))
    if after_unique > before_unique:
        print(f"二次拆分后：款式数 {before_unique} -> {after_unique}")
        best_k = after_unique
    return best_labels, best_k


def assign_auxiliary_images(
    aux_paths: Sequence[Path],
    aux_embeddings: np.ndarray,
    product_paths: Sequence[Path],
    product_embeddings: np.ndarray,
    product_labels: Sequence[int],
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    confidence_margin: float = DEFAULT_CONFIDENCE_MARGIN,
):
    """
    将截图/详情页/未检测到主体的辅助图片按视觉相似度分配到已有款式。
    低置信度或低相似度则归入 unmatched。
    """
    cluster_centers: Dict[int, np.ndarray] = {}
    label_avg_nums: Dict[int, float] = {}

    for label in sorted(set(int(l) for l in product_labels)):
        indices = [i for i, l in enumerate(product_labels) if int(l) == label]
        cluster_embs = product_embeddings[indices]
        cluster_centers[label] = np.mean(cluster_embs, axis=0)
        cluster_nums = [extract_image_number(product_paths[i].name) for i in indices]
        label_avg_nums[label] = float(np.mean(cluster_nums)) if cluster_nums else 0.0

    assigned: Dict[str, int] = {}
    unmatched: List[Path] = []

    print("\n分配辅助图片到款式（基于视觉特征相似度）...")
    print(f"  已计算 {len(cluster_centers)} 个款式的特征中心")

    for i, aux_path in enumerate(aux_paths):
        aux_emb = aux_embeddings[i]
        aux_num = extract_image_number(aux_path.name)

        similarities = {}
        for label, center in cluster_centers.items():
            similarity = float(np.dot(aux_emb, center) / (np.linalg.norm(aux_emb) * np.linalg.norm(center)))
            similarities[label] = similarity

        sorted_sims = sorted(similarities.items(), key=lambda x: -x[1])
        best_label, best_sim = sorted_sims[0]
        second_label, second_sim = sorted_sims[1] if len(sorted_sims) > 1 else (None, 0.0)
        confidence = best_sim - second_sim if second_label is not None else 1.0

        assigned_label = None
        reason = ""
        if best_sim < similarity_threshold:
            unmatched.append(aux_path)
            reason = f"未匹配 (相似度{best_sim:.3f} < {similarity_threshold:.2f})"
        elif confidence >= confidence_margin:
            assigned_label = best_label
            reason = f"视觉高置信 (相似度:{best_sim:.3f}, 领先{confidence:.3f})"
        else:
            num_distances = {label: abs(aux_num - avg_num) for label, avg_num in label_avg_nums.items()}
            closest_by_num = min(num_distances.items(), key=lambda x: x[1])
            assigned_label = int(closest_by_num[0])
            reason = f"视觉低置信 (领先{confidence:.3f}) + 编号辅助 (距离{closest_by_num[1]:.0f})"

        if assigned_label is not None:
            assigned[str(aux_path)] = assigned_label
            sim_str = ", ".join([f"款式{l + 1}:{s:.3f}" for l, s in sorted_sims])
            print(f"  {aux_path.name} → 款式{assigned_label + 1} ({reason}, {sim_str})")
        else:
            print(f"  {aux_path.name} → {reason}")

    return assigned, unmatched


# -----------------------------
# 输出整理
# -----------------------------
def organize_images(all_paths: Sequence[Path], labels: Sequence[int], output_folder: str | Path, unmatched_aux: Optional[Sequence[Path]] = None):
    """根据标签将图片复制到目标文件夹。"""
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    clusters: Dict[int, List[Path]] = defaultdict(list)
    for path, label in zip(all_paths, labels):
        clusters[int(label)].append(path)

    stats = []
    for label in sorted(clusters.keys()):
        if label < 0:
            continue

        paths = clusters[label]
        folder_name = f"款式_{label + 1:02d}_共{len(paths)}张"
        style_folder = output_path / folder_name
        style_folder.mkdir(exist_ok=True)

        for img_path in paths:
            shutil.copy2(img_path, style_folder / img_path.name)

        stats.append({
            "label": label,
            "count": len(paths),
            "folder": folder_name,
        })
        print(f"  {folder_name}: {len(paths)} 张")

    if unmatched_aux:
        unmatched_folder = output_path / "款式_待分类_辅助图片"
        unmatched_folder.mkdir(exist_ok=True)
        for path in unmatched_aux:
            shutil.copy2(path, unmatched_folder / path.name)
        print(f"  款式_待分类_辅助图片：{len(unmatched_aux)} 张")

    return stats


# -----------------------------
# 主流程
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="服装图片自动分类工具（重构版 v3）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python classify_images_byGPT_v3.py ~/Downloads/商品图
  python classify_images_byGPT_v3.py ~/Downloads/商品图 -k 4
  python classify_images_byGPT_v3.py ~/Downloads/商品图 -o ~/Desktop/分类结果
  python classify_images_byGPT_v3.py ~/Downloads/商品图 --similarity-threshold 0.55 --confidence-margin 0.08
""",
    )
    parser.add_argument("input_folder", help="输入文件夹路径")
    parser.add_argument("-o", "--output", help="输出文件夹路径")
    parser.add_argument("-k", "--clusters", type=int, help="强制指定款式数量")
    parser.add_argument("--min-cluster-size", type=int, default=5, help="最小聚类规模估计（默认：5）")
    parser.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD,
                        help=f"辅助图最低相似度阈值（默认：{DEFAULT_SIMILARITY_THRESHOLD}")
    parser.add_argument("--confidence-margin", type=float, default=DEFAULT_CONFIDENCE_MARGIN,
                        help=f"辅助图高置信领先幅度（默认：{DEFAULT_CONFIDENCE_MARGIN}")
    parser.add_argument("--clip-model", default="ViT-B/32", help="CLIP 模型名称（默认：ViT-B/32）")
    parser.add_argument("--no-yolo-crop", action="store_true", help="禁用 YOLO 主体裁剪")
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(args.input_folder, "classified_byGPT_v3")

    print("\n" + "=" * 60)
    print("服装图片自动分类工具（重构版 v3 by GPT）")
    print("=" * 60)
    print(f"输入：{args.input_folder}")
    print(f"输出：{args.output}")
    print("=" * 60 + "\n")

    all_image_paths = load_images_from_folder(args.input_folder)
    if not all_image_paths:
        print("错误：未找到任何图片文件")
        return

    print("\n去重处理...")
    unique_input_paths, _ = deduplicate_paths(all_image_paths)
    if not unique_input_paths:
        print("错误：去重后没有可处理图片")
        return

    embeddings, valid_paths, subject_flags, concat_flags = extract_clip_features(
        unique_input_paths,
        model_name=args.clip_model,
        use_yolo_crop=not args.no_yolo_crop,
    )

    if len(valid_paths) == 0:
        print("错误：没有成功提取特征的图片")
        return

    roles = [classify_image_role(p, detected_subject=s) for p, s in zip(valid_paths, subject_flags)]
    product_indices = [i for i, role in enumerate(roles) if role == "product"]
    aux_indices = [i for i, role in enumerate(roles) if role != "product"]

    product_paths = [valid_paths[i] for i in product_indices]
    aux_paths = [valid_paths[i] for i in aux_indices]
    product_embeddings = embeddings[product_indices] if product_indices else np.array([])
    aux_embeddings = embeddings[aux_indices] if aux_indices else np.array([])

    print(f"\n  商品图候选：{len(product_paths)} 张")
    print(f"  辅助图片候选：{len(aux_paths)} 张")
    print(f"  检测到主体：{sum(subject_flags)} 张")
    print(f"  检测到拼接图：{sum(concat_flags)} 张")

    if len(product_paths) == 0:
        print("错误：未识别到可聚类的商品图")
        return

    print("\n" + "=" * 60)
    print("聚类（视觉特征 + 编号连续性）")
    print("=" * 60)

    product_labels, best_k = cluster_with_number_constraint(
        product_paths,
        product_embeddings,
        min_cluster_size=args.min_cluster_size,
    )

    if args.clusters is not None and args.clusters != best_k:
        print(f"\n用户指定 {args.clusters} 个款式，按指定值重新聚类...")
        nums = np.array([extract_image_number(p.name) for p in product_paths])
        n_samples = len(product_embeddings)
        sorted_indices = np.argsort(nums)
        sorted_nums = nums[sorted_indices]
        num_gaps = np.diff(sorted_nums)
        gap_threshold = max(5, np.median(num_gaps)) if len(num_gaps) else 5

        connectivity = np.zeros((n_samples, n_samples), dtype=bool)
        for i in range(n_samples - 1):
            if num_gaps[i] <= gap_threshold:
                idx1, idx2 = sorted_indices[i], sorted_indices[i + 1]
                connectivity[idx1, idx2] = True
                connectivity[idx2, idx1] = True

        agg = AgglomerativeClustering(n_clusters=args.clusters, connectivity=connectivity, linkage="ward")
        product_labels = agg.fit_predict(product_embeddings)
        product_labels = reorder_labels_by_number(product_labels, nums)
        product_labels = fix_boundary_disputes(product_labels, product_paths, product_embeddings)
        best_k = args.clusters

    try:
        score = silhouette_score(product_embeddings, product_labels, metric="cosine") if len(set(product_labels)) > 1 else 0.0
    except Exception:
        score = 0.0

    print(f"\n最终聚类: {best_k} 个款式")
    print(f"轮廓系数: {score:.3f}")
    print("各款式编号范围：")
    for label in sorted(set(int(l) for l in product_labels)):
        nums = [extract_image_number(p.name) for p, l in zip(product_paths, product_labels) if int(l) == label]
        print(f"  款式{label + 1}: {min(nums)}-{max(nums)} ({len(nums)}张)")

    all_label_map = {str(path): int(label) for path, label in zip(product_paths, product_labels)}
    unmatched_aux: List[Path] = []

    if len(aux_paths) > 0:
        assigned_aux, unmatched_aux = assign_auxiliary_images(
            aux_paths,
            aux_embeddings,
            product_paths,
            product_embeddings,
            product_labels,
            similarity_threshold=args.similarity_threshold,
            confidence_margin=args.confidence_margin,
        )
        all_label_map.update(assigned_aux)
        for path in unmatched_aux:
            all_label_map[str(path)] = -1

    final_labels = np.array([all_label_map[str(p)] for p in valid_paths])
    label_counts = Counter(final_labels)
    print(f"\n各类别图片数量：{dict(sorted(label_counts.items()))}")

    print("\n" + "=" * 60)
    print("整理图片")
    print("=" * 60)
    stats = organize_images(valid_paths, final_labels, args.output, unmatched_aux=unmatched_aux)

    print("\n" + "=" * 60)
    print(f"完成！共 {len(stats)} 个款式")
    print(f"结果保存在：{args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
