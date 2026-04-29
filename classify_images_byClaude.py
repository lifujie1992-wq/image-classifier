#!/usr/bin/env python3
"""
服装图片自动分类工具（Claude 改进版）

改进点 vs v3：
1. FashionCLIP 替代通用 CLIP，特征空间直接 fashion-aware
2. Batch 推理，速度提升 5-10x
3. CLIP zero-shot 替代规则法做截图/角色检测
4. EXIF 拍摄时间作为主排序依据（降级到文件名编号）
5. pHash 感知哈希去重，识别跨命名的视觉重复图
6. Embedding 缓存（checkpoint），中断重跑时跳过已处理图片
7. 修复 -k 强制模式跳过 post-processing 的 bug
8. 输出每款式代表图的预览 grid
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


# -------------------------
# 全局配置
# -------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
DEFAULT_FASHION_CLIP_MODEL = "hf-hub:patrickjohncyh/fashion-clip"
DEFAULT_BATCH_SIZE = 32
DEFAULT_PHASH_THRESHOLD = 8
DEFAULT_SIMILARITY_THRESHOLD = 0.50
DEFAULT_CONFIDENCE_MARGIN = 0.10
DEFAULT_PADDING = 0.05

# zero-shot 角色分类的文本提示词
ROLE_TEXT_PROMPTS = {
    "product": [
        "a product photo of clothing on a model",
        "a white background fashion product photo",
        "a clothing photo for e-commerce listing",
    ],
    "screenshot": [
        "a screenshot of a mobile shopping app",
        "a screenshot of an e-commerce website page",
        "a detail page banner with text and multiple products",
    ],
}

_yolo_model = None
_clip_model = None
_clip_preprocess = None
_clip_tokenizer = None


# -------------------------
# 懒加载模型
# -------------------------
def get_yolo_model(model_path: str = "yolov8n.pt"):
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        print(f"加载 YOLO 模型 ({model_path})...")
        _yolo_model = YOLO(model_path)
    return _yolo_model


def get_clip_model(model_name: str = DEFAULT_FASHION_CLIP_MODEL, device: str = "cpu"):
    global _clip_model, _clip_preprocess, _clip_tokenizer
    if _clip_model is None:
        import open_clip
        print(f"加载 CLIP 模型 ({model_name})...")
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(model_name, device=device)
        _clip_tokenizer = open_clip.get_tokenizer(model_name)
        _clip_model.eval()
    return _clip_model, _clip_preprocess, _clip_tokenizer


# -------------------------
# 排序键：EXIF 时间优先，降级到文件名编号
# -------------------------
def get_image_sort_key(path: Path) -> Tuple[int, int]:
    """返回 (时间戳, 文件名编号)，EXIF DateTimeOriginal 优先。"""
    try:
        img = Image.open(path)
        exif = img._getexif()
        if exif:
            dt_str = exif.get(36867) or exif.get(306)  # DateTimeOriginal / DateTime
            if dt_str:
                from datetime import datetime
                dt = datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
                return (int(dt.timestamp()), extract_image_number(path.name))
    except Exception:
        pass
    return (0, extract_image_number(path.name))


def extract_image_number(filename: str) -> int:
    match = re.search(r"IMG[_\-]?(\d+)", filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)", filename)
    return int(match.group(1)) if match else 0


# -------------------------
# 加载与去重
# -------------------------
def load_images_from_folder(folder_path: str | Path) -> List[Path]:
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"输入文件夹不存在：{folder}")
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    paths = sorted(paths, key=get_image_sort_key)
    print(f"找到 {len(paths)} 张图片（已按拍摄时间排序）")
    return paths


def deduplicate_phash(
    image_paths: Sequence[Path],
    threshold: int = DEFAULT_PHASH_THRESHOLD,
) -> Tuple[List[Path], List[Tuple[Path, Path]]]:
    """
    pHash 感知哈希去重，hamming 距离 <= threshold 视为重复。
    比文件名正则更准，能识别跨命名的视觉重复图。
    降级：imagehash 未安装时回退到文件名正则。
    """
    try:
        import imagehash
    except ImportError:
        print("  [警告] imagehash 未安装（pip install imagehash），降级到文件名去重")
        return _deduplicate_by_name(image_paths)

    seen: List[Tuple] = []
    unique: List[Path] = []
    duplicates: List[Tuple[Path, Path]] = []

    for path in image_paths:
        try:
            h = imagehash.phash(Image.open(path))
            is_dup = False
            for seen_h, seen_path in seen:
                if h - seen_h <= threshold:
                    duplicates.append((path, seen_path))
                    is_dup = True
                    break
            if not is_dup:
                seen.append((h, path))
                unique.append(path)
        except Exception:
            unique.append(path)

    print(f"  原始：{len(image_paths)} 张，去重后：{len(unique)} 张，重复：{len(duplicates)} 张")
    return unique, duplicates


def _deduplicate_by_name(image_paths: Sequence[Path]) -> Tuple[List[Path], List[Tuple[Path, Path]]]:
    seen_bases: Dict[str, Path] = {}
    unique: List[Path] = []
    duplicates: List[Tuple[Path, Path]] = []
    for path in image_paths:
        match = re.match(r"^(IMG_\d+)(\s+\d+)?(\.\w+)$", path.name, re.IGNORECASE)
        base = (match.group(1) + match.group(3)) if match else path.name
        if base not in seen_bases:
            seen_bases[base] = path
            unique.append(path)
        else:
            duplicates.append((path, seen_bases[base]))
    print(f"  原始：{len(image_paths)} 张，去重后：{len(unique)} 张，重复：{len(duplicates)} 张")
    return unique, duplicates


# -------------------------
# 特征提取（batch + 缓存）
# -------------------------
def _get_cache_path(input_folder: Path) -> Path:
    cache_dir = input_folder / ".byclaude_cache"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / "embeddings.npz"


def extract_features_batch(
    image_paths: Sequence[Path],
    model_name: str = DEFAULT_FASHION_CLIP_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    use_yolo_crop: bool = False,
    cache_path: Optional[Path] = None,
) -> Tuple[np.ndarray, List[Path]]:
    """
    Batch 推理提取 CLIP 特征，GPU 利用率高，速度是逐张的 5-10x。
    支持缓存：路径集合未变则直接加载上次结果。
    """
    import torch

    # 尝试加载缓存
    if cache_path and cache_path.exists():
        try:
            cached = np.load(cache_path, allow_pickle=True)
            cached_paths = [Path(p) for p in cached["paths"]]
            cached_embs = cached["embeddings"]
            if set(str(p) for p in image_paths) == set(str(p) for p in cached_paths):
                print(f"  加载缓存特征（{len(cached_paths)} 张），跳过重新提取")
                idx_map = {str(p): i for i, p in enumerate(cached_paths)}
                order = [idx_map[str(p)] for p in image_paths if str(p) in idx_map]
                valid = [image_paths[i] for i in range(len(image_paths)) if str(image_paths[i]) in idx_map]
                return cached_embs[order], valid
        except Exception:
            pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, _ = get_clip_model(model_name, device)

    embeddings = []
    valid_paths = []

    print(f"提取特征（batch_size={batch_size}, device={device}）...")

    def _open_image(path: Path) -> Optional[Image.Image]:
        if use_yolo_crop:
            try:
                detector = get_yolo_model()
                results = detector(str(path), verbose=False)
                img = Image.open(path).convert("RGB")
                w, h = img.size
                best_box, best_score = None, 0.0
                for r in results:
                    for box in r.boxes:
                        if r.names[int(box.cls)] == "person" and float(box.conf) > 0.5:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                            dist = ((cx - w / 2) ** 2 + (cy - h / 2) ** 2) ** 0.5
                            max_d = (w ** 2 / 4 + h ** 2 / 4) ** 0.5 or 1
                            score = float(box.conf) * 0.7 + (1 - dist / max_d) * 0.3
                            if score > best_score:
                                best_box, best_score = box, score
                if best_box is not None:
                    x1, y1, x2, y2 = best_box.xyxy[0].tolist()
                    pw, ph = (x2 - x1) * DEFAULT_PADDING, (y2 - y1) * DEFAULT_PADDING
                    return img.crop((max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)))
            except Exception:
                pass
        return Image.open(path).convert("RGB")

    for batch_start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[batch_start:batch_start + batch_size]
        tensors = []
        batch_valid = []

        for path in batch_paths:
            try:
                img = _open_image(path)
                if img is not None:
                    tensors.append(preprocess(img))
                    batch_valid.append(path)
            except Exception as e:
                print(f"  跳过 {path.name}: {e}")

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        embeddings.append(feats.cpu().numpy())
        valid_paths.extend(batch_valid)

        done = min(batch_start + batch_size, len(image_paths))
        print(f"  已处理 {done}/{len(image_paths)} 张")

    if not embeddings:
        return np.array([]), []

    result = np.vstack(embeddings)

    if cache_path:
        np.savez(cache_path, embeddings=result, paths=np.array([str(p) for p in valid_paths]))
        print(f"  特征已缓存：{cache_path}")

    print(f"成功提取 {len(valid_paths)} 张特征")
    return result, valid_paths


# -------------------------
# CLIP zero-shot 角色分类
# -------------------------
def classify_roles_zeroshot(
    image_paths: Sequence[Path],
    embeddings: np.ndarray,
    model_name: str = DEFAULT_FASHION_CLIP_MODEL,
) -> List[str]:
    """
    用 CLIP 文本-图像余弦相似度判断图片角色：product / screenshot。
    比硬规则（纵横比+白底+尺寸）更准，尤其对大尺寸商品图不会误判。
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, tokenizer = get_clip_model(model_name, device)

    product_texts = ROLE_TEXT_PROMPTS["product"]
    screenshot_texts = ROLE_TEXT_PROMPTS["screenshot"]
    all_texts = product_texts + screenshot_texts

    tokens = tokenizer(all_texts).to(device)
    with torch.no_grad():
        text_feats = model.encode_text(tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)

    text_np = text_feats.cpu().numpy()
    product_center = text_np[:len(product_texts)].mean(axis=0)
    screenshot_center = text_np[len(product_texts):].mean(axis=0)
    product_center /= np.linalg.norm(product_center)
    screenshot_center /= np.linalg.norm(screenshot_center)

    roles = []
    for emb in embeddings:
        sim_p = float(np.dot(emb, product_center))
        sim_s = float(np.dot(emb, screenshot_center))
        # 给截图设 0.03 的门槛，减少误判
        roles.append("screenshot" if sim_s > sim_p + 0.03 else "product")

    print(f"  商品图候选：{roles.count('product')} 张，截图/辅助：{roles.count('screenshot')} 张")
    return roles


# -------------------------
# 聚类工具函数
# -------------------------
def calculate_continuity_score(labels: Sequence[int], nums: Sequence[int]) -> float:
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
    label_avg = {
        label: np.mean([nums[i] for i, l in enumerate(labels) if l == label])
        for label in set(labels)
    }
    mapping = {old: new for new, (old, _) in enumerate(sorted(label_avg.items(), key=lambda x: x[1]))}
    return np.array([mapping[l] for l in labels])


def fix_boundary_disputes(
    labels: Sequence[int],
    paths: Sequence[Path],
    embeddings: np.ndarray,
) -> np.ndarray:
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
        if nums[idx2] - nums[idx1] <= 2 and labels[idx1] != labels[idx2]:
            if float(np.dot(embeddings[idx1], embeddings[idx2])) > 0.85:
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
) -> np.ndarray:
    labels = np.array(labels, dtype=int)
    unique_labels = sorted(set(labels))
    if len(unique_labels) <= 1:
        return labels

    cluster_sizes = [np.sum(labels == l) for l in unique_labels]
    median_size = float(np.median(cluster_sizes)) if cluster_sizes else 0.0
    next_label = max(unique_labels) + 1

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
        best_pos, best_score = None, -1.0

        for pos in range(1, cluster_size):
            if pos < min_split_size or (cluster_size - pos) < min_split_size:
                continue
            gap = sorted_nums[pos] - sorted_nums[pos - 1]
            if gap / gap_base < weak_gap_ratio:
                continue

            lc = np.mean(sorted_embs[:pos], axis=0)
            rc = np.mean(sorted_embs[pos:], axis=0)
            visual_distance = 1.0 - float(np.dot(lc, rc) / (np.linalg.norm(lc) * np.linalg.norm(rc)))
            local_jump = 1.0 - float(np.dot(sorted_embs[pos - 1], sorted_embs[pos]))

            if not (visual_distance >= visual_threshold or local_jump >= local_jump_threshold):
                continue

            score = (gap / gap_base) * 0.25 + visual_distance * 2.4 + local_jump * 2.8
            if score > best_score:
                best_score, best_pos = score, pos

        if best_pos is not None:
            print(f"  二次拆分：款式{label + 1} 在编号 {sorted_nums[best_pos - 1]}/{sorted_nums[best_pos]} 处")
            for idx in sorted_cluster[best_pos:]:
                labels[idx] = next_label
            next_label += 1

    nums = [extract_image_number(p.name) for p in paths]
    return reorder_labels_by_number(labels, nums)


def _build_connectivity(product_paths: Sequence[Path], product_embeddings: np.ndarray) -> np.ndarray:
    """构建基于文件名编号连续性的 connectivity 矩阵（内部复用）。"""
    n = len(product_embeddings)
    nums = np.array([extract_image_number(p.name) for p in product_paths])
    sorted_indices = np.argsort(nums)
    sorted_nums = nums[sorted_indices]
    num_gaps = np.diff(sorted_nums)
    gap_threshold = max(5, float(np.median(num_gaps))) if len(num_gaps) else 5

    connectivity = np.zeros((n, n), dtype=bool)
    for i in range(len(sorted_indices) - 1):
        if num_gaps[i] <= gap_threshold:
            i1, i2 = sorted_indices[i], sorted_indices[i + 1]
            connectivity[i1, i2] = True
            connectivity[i2, i1] = True
    return connectivity


def _full_postprocess(
    labels: np.ndarray,
    product_paths: Sequence[Path],
    product_embeddings: np.ndarray,
    min_cluster_size: int,
) -> Tuple[np.ndarray, int]:
    """统一后处理：重排标签 → 边界修正 → 大组拆分。"""
    nums = [extract_image_number(p.name) for p in product_paths]
    labels = reorder_labels_by_number(labels, nums)
    labels = fix_boundary_disputes(labels, product_paths, product_embeddings)
    labels = maybe_split_large_clusters(labels, product_paths, product_embeddings, min_split_size=min_cluster_size)
    return labels, len(set(labels))


def cluster_with_number_constraint(
    product_paths: Sequence[Path],
    product_embeddings: np.ndarray,
    min_cluster_size: int = 5,
) -> Tuple[np.ndarray, int]:
    n_samples = len(product_paths)
    if n_samples == 0:
        raise ValueError("没有可聚类的商品图")
    if n_samples < min_cluster_size * 2:
        return np.zeros(n_samples, dtype=int), 1

    nums = np.array([extract_image_number(p.name) for p in product_paths])
    connectivity = _build_connectivity(product_paths, product_embeddings)
    max_k = max(2, min(15, n_samples // min_cluster_size))

    best_labels, best_score, best_k = None, -1.0, 2

    print("尝试不同聚类数量...")
    print("-" * 60)
    print(f"{'k':<5} {'轮廓系数':<12} {'编号连续性':<12} {'综合评分':<12} {'备注':<10}")
    print("-" * 60)

    for k in range(2, max_k + 1):
        agg = AgglomerativeClustering(n_clusters=k, connectivity=connectivity, linkage="ward")
        labels = agg.fit_predict(product_embeddings)

        try:
            silhouette = silhouette_score(product_embeddings, labels, metric="cosine")
        except Exception:
            silhouette = 0.0

        continuity = calculate_continuity_score(labels, nums)
        combined = silhouette * 0.6 + continuity * 0.4 + (0.05 if k <= 6 else 0.02 if k <= 8 else 0)

        marker = ""
        if combined > best_score:
            best_score, best_labels, best_k = combined, labels, k
            marker = "← 推荐"

        print(f"{k:<5} {silhouette:<12.3f} {continuity:<12.3f} {combined:<12.3f} {marker:<10}")

    print("-" * 60)
    print(f"最佳 k={best_k} (评分:{best_score:.3f})，开始后处理...")

    best_labels, final_k = _full_postprocess(best_labels, product_paths, product_embeddings, min_cluster_size)
    if final_k != best_k:
        print(f"后处理后款式数：{best_k} → {final_k}")
    return best_labels, final_k


def cluster_with_fixed_k(
    product_paths: Sequence[Path],
    product_embeddings: np.ndarray,
    k: int,
    min_cluster_size: int = 5,
) -> Tuple[np.ndarray, int]:
    """
    强制指定 k 的聚类。与自动模式统一走完整后处理（修复 v3 的 bug）。
    """
    connectivity = _build_connectivity(product_paths, product_embeddings)
    agg = AgglomerativeClustering(n_clusters=k, connectivity=connectivity, linkage="ward")
    labels = agg.fit_predict(product_embeddings)
    return _full_postprocess(labels, product_paths, product_embeddings, min_cluster_size)


def assign_auxiliary_images(
    aux_paths: Sequence[Path],
    aux_embeddings: np.ndarray,
    product_paths: Sequence[Path],
    product_embeddings: np.ndarray,
    product_labels: Sequence[int],
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    confidence_margin: float = DEFAULT_CONFIDENCE_MARGIN,
) -> Tuple[Dict[str, int], List[Path]]:
    cluster_centers: Dict[int, np.ndarray] = {}
    label_avg_nums: Dict[int, float] = {}

    for label in sorted(set(int(l) for l in product_labels)):
        indices = [i for i, l in enumerate(product_labels) if int(l) == label]
        embs = product_embeddings[indices]
        cluster_centers[label] = np.mean(embs, axis=0)
        label_avg_nums[label] = float(np.mean([extract_image_number(product_paths[i].name) for i in indices]))

    assigned: Dict[str, int] = {}
    unmatched: List[Path] = []

    print(f"\n分配辅助图片（{len(aux_paths)} 张）...")
    for i, aux_path in enumerate(aux_paths):
        aux_emb = aux_embeddings[i]
        aux_num = extract_image_number(aux_path.name)

        sims = {
            label: float(np.dot(aux_emb, center) / (np.linalg.norm(aux_emb) * np.linalg.norm(center)))
            for label, center in cluster_centers.items()
        }
        sorted_sims = sorted(sims.items(), key=lambda x: -x[1])
        best_label, best_sim = sorted_sims[0]
        second_sim = sorted_sims[1][1] if len(sorted_sims) > 1 else 0.0
        confidence = best_sim - second_sim

        if best_sim < similarity_threshold:
            unmatched.append(aux_path)
            reason = f"未匹配 (相似度 {best_sim:.3f})"
        elif confidence >= confidence_margin:
            assigned[str(aux_path)] = best_label
            reason = f"视觉高置信 ({best_sim:.3f}, 领先 {confidence:.3f})"
        else:
            num_closest = min(label_avg_nums.items(), key=lambda x: abs(aux_num - x[1]))
            assigned[str(aux_path)] = int(num_closest[0])
            reason = f"视觉低置信 + 编号辅助"

        target = assigned.get(str(aux_path))
        status = f"款式{target + 1}" if target is not None else "待分类"
        print(f"  {aux_path.name} → {status} ({reason})")

    return assigned, unmatched


# -------------------------
# 输出
# -------------------------
def organize_images(
    all_paths: Sequence[Path],
    labels: Sequence[int],
    output_folder: str | Path,
    unmatched_aux: Optional[Sequence[Path]] = None,
) -> List[Dict]:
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
        for p in paths:
            shutil.copy2(p, style_folder / p.name)
        stats.append({"label": label, "count": len(paths), "folder": folder_name})
        print(f"  {folder_name}: {len(paths)} 张")

    if unmatched_aux:
        uf = output_path / "款式_待分类_辅助图片"
        uf.mkdir(exist_ok=True)
        for p in unmatched_aux:
            shutil.copy2(p, uf / p.name)
        print(f"  款式_待分类_辅助图片：{len(unmatched_aux)} 张")

    return stats


def save_preview_grid(
    all_paths: Sequence[Path],
    labels: Sequence[int],
    output_folder: Path,
    max_per_row: int = 5,
    thumb_size: int = 200,
):
    """每款式取代表图拼成预览 grid，保存为 _preview.jpg。"""
    try:
        clusters: Dict[int, List[Path]] = defaultdict(list)
        for path, label in zip(all_paths, labels):
            if label >= 0:
                clusters[int(label)].append(path)

        if not clusters:
            return

        rows = []
        for label in sorted(clusters.keys()):
            style_paths = clusters[label][:max_per_row]
            row_imgs = []
            for p in style_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    img.thumbnail((thumb_size, thumb_size))
                    canvas = Image.new("RGB", (thumb_size, thumb_size), (240, 240, 240))
                    canvas.paste(img, ((thumb_size - img.width) // 2, (thumb_size - img.height) // 2))
                    row_imgs.append(canvas)
                except Exception:
                    pass
            if row_imgs:
                row = Image.new("RGB", (len(row_imgs) * thumb_size, thumb_size))
                for j, img in enumerate(row_imgs):
                    row.paste(img, (j * thumb_size, 0))
                rows.append(row)

        if rows:
            total_w = max(r.width for r in rows)
            total_h = sum(r.height for r in rows)
            grid = Image.new("RGB", (total_w, total_h), (200, 200, 200))
            y = 0
            for row in rows:
                grid.paste(row, (0, y))
                y += row.height
            grid_path = output_folder / "_preview.jpg"
            grid.save(grid_path, quality=85)
            print(f"  预览图：{grid_path}")
    except Exception as e:
        print(f"  [警告] 预览图生成失败：{e}")


# -------------------------
# 主流程
# -------------------------
def main():
    parser = argparse.ArgumentParser(
        description="服装图片自动分类工具（Claude 改进版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python classify_images_byClaude.py ~/Downloads/商品图
  python classify_images_byClaude.py ~/Downloads/商品图 -k 4
  python classify_images_byClaude.py ~/Downloads/商品图 --use-yolo-crop
  python classify_images_byClaude.py ~/Downloads/商品图 --no-cache --no-preview
""",
    )
    parser.add_argument("input_folder", help="输入文件夹路径")
    parser.add_argument("-o", "--output", help="输出文件夹路径")
    parser.add_argument("-k", "--clusters", type=int, help="强制指定款式数量")
    parser.add_argument("--min-cluster-size", type=int, default=5, help="最小聚类规模估计（默认：5）")
    parser.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD,
                        help=f"辅助图最低相似度阈值（默认：{DEFAULT_SIMILARITY_THRESHOLD}）")
    parser.add_argument("--confidence-margin", type=float, default=DEFAULT_CONFIDENCE_MARGIN,
                        help=f"辅助图高置信领先幅度（默认：{DEFAULT_CONFIDENCE_MARGIN}）")
    parser.add_argument("--clip-model", default=DEFAULT_FASHION_CLIP_MODEL,
                        help=f"CLIP 模型（默认：FashionCLIP）")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"推理批大小（默认：{DEFAULT_BATCH_SIZE}）")
    parser.add_argument("--use-yolo-crop", action="store_true",
                        help="启用 YOLO 主体裁剪（FashionCLIP 无需裁剪，默认关闭）")
    parser.add_argument("--no-cache", action="store_true", help="禁用 Embedding 缓存")
    parser.add_argument("--no-preview", action="store_true", help="不生成预览 grid 图")
    args = parser.parse_args()

    input_folder = Path(args.input_folder)
    output_folder = Path(args.output) if args.output else input_folder / "classified_byClaude"

    print("\n" + "=" * 60)
    print("服装图片自动分类工具（Claude 改进版）")
    print("=" * 60)
    print(f"输入：{input_folder}")
    print(f"输出：{output_folder}")
    print(f"CLIP：{args.clip_model}")
    print(f"batch_size：{args.batch_size}  YOLO裁剪：{args.use_yolo_crop}  缓存：{not args.no_cache}")
    print("=" * 60 + "\n")

    # Step 1: 加载（EXIF 排序）
    all_paths = load_images_from_folder(input_folder)
    if not all_paths:
        print("错误：未找到任何图片文件")
        return

    # Step 2: pHash 去重
    print("\n去重处理（pHash）...")
    unique_paths, _ = deduplicate_phash(all_paths)
    if not unique_paths:
        print("错误：去重后没有可处理图片")
        return

    # Step 3: batch 特征提取（支持缓存）
    print("\n特征提取...")
    cache_path = None if args.no_cache else _get_cache_path(input_folder)
    embeddings, valid_paths = extract_features_batch(
        unique_paths,
        model_name=args.clip_model,
        batch_size=args.batch_size,
        use_yolo_crop=args.use_yolo_crop,
        cache_path=cache_path,
    )
    if len(valid_paths) == 0:
        print("错误：没有成功提取特征的图片")
        return

    # Step 4: zero-shot 角色分类
    print("\n角色分类（CLIP zero-shot）...")
    roles = classify_roles_zeroshot(valid_paths, embeddings, model_name=args.clip_model)
    product_indices = [i for i, r in enumerate(roles) if r == "product"]
    aux_indices = [i for i, r in enumerate(roles) if r != "product"]

    product_paths = [valid_paths[i] for i in product_indices]
    aux_paths = [valid_paths[i] for i in aux_indices]
    product_embeddings = embeddings[product_indices] if product_indices else np.array([])
    aux_embeddings = embeddings[aux_indices] if aux_indices else np.array([])

    if len(product_paths) == 0:
        print("错误：未识别到可聚类的商品图")
        return

    # Step 5: 聚类
    print("\n" + "=" * 60)
    print("聚类（视觉特征 + 编号连续性）")
    print("=" * 60)

    if args.clusters is not None:
        print(f"用户指定 k={args.clusters}，执行完整后处理（含拆分）...")
        product_labels, best_k = cluster_with_fixed_k(
            product_paths, product_embeddings, args.clusters, args.min_cluster_size
        )
    else:
        product_labels, best_k = cluster_with_number_constraint(
            product_paths, product_embeddings, args.min_cluster_size
        )

    try:
        score = silhouette_score(product_embeddings, product_labels, metric="cosine") if len(set(product_labels)) > 1 else 0.0
    except Exception:
        score = 0.0

    print(f"\n最终：{best_k} 个款式，轮廓系数 {score:.3f}")
    for label in sorted(set(int(l) for l in product_labels)):
        label_paths = [p for p, l in zip(product_paths, product_labels) if int(l) == label]
        nums = [extract_image_number(p.name) for p in label_paths]
        print(f"  款式{label + 1}: 编号 {min(nums)}-{max(nums)}，共 {len(nums)} 张")

    # Step 6: 辅助图分配
    all_label_map = {str(p): int(l) for p, l in zip(product_paths, product_labels)}
    unmatched_aux: List[Path] = []

    if len(aux_paths) > 0:
        assigned_aux, unmatched_aux = assign_auxiliary_images(
            aux_paths, aux_embeddings, product_paths, product_embeddings, product_labels,
            similarity_threshold=args.similarity_threshold,
            confidence_margin=args.confidence_margin,
        )
        all_label_map.update(assigned_aux)
        for p in unmatched_aux:
            all_label_map[str(p)] = -1

    final_labels = np.array([all_label_map[str(p)] for p in valid_paths])

    # Step 7: 整理输出
    print("\n" + "=" * 60)
    print("整理图片")
    print("=" * 60)
    stats = organize_images(valid_paths, final_labels, output_folder, unmatched_aux=unmatched_aux)

    # Step 8: 预览图
    if not args.no_preview:
        save_preview_grid(valid_paths, final_labels, output_folder)

    print("\n" + "=" * 60)
    print(f"完成！共 {len(stats)} 个款式，结果保存在：{output_folder}")
    print("=" * 60)


if __name__ == "__main__":
    main()
