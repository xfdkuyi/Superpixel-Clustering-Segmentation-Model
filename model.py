import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
from skimage.segmentation import slic, mark_boundaries
from skimage.morphology import binary_dilation, disk
from sklearn.cluster import AgglomerativeClustering,KMeans
from sklearn.preprocessing import MinMaxScaler
from skimage.feature import graycomatrix, graycoprops
from multiprocessing import Pool, cpu_count
from skimage.segmentation import find_boundaries
from skimage.feature import hog
import csv
from scipy.ndimage import gaussian_filter, sobel, rotate
from skimage.morphology import binary_dilation, binary_erosion, disk
from collections import defaultdict
from matplotlib import colormaps
from skimage.morphology import convex_hull_image
import tifffile as tiff
import shutil

from skimage.segmentation import felzenszwalb, relabel_sequential

def get_felzenszwalb_segments(image, scale=100, sigma=0, min_size=100):
    segments = felzenszwalb(image, scale=scale, sigma=sigma, min_size=min_size)
    segments, _, _ = relabel_sequential(segments)
    return segments


def get_seeds_segments(image, num_superpixels=200, num_levels=4, prior=2, num_histogram_bins=5):
    """
    使用 OpenCV 的 SEEDS 算法进行超像素分割。
    参数：
        - image: 输入图像 (必须为 3 通道 BGR)
        - num_superpixels: 期望的超像素数
        - num_levels: 图像金字塔层数
        - prior: 直方图先验类型（0: 无先验, 1: 均匀, 2: 正态）
        - num_histogram_bins: 用于颜色直方图的 bin 数
    返回：
        - segments: 超像素标签图 (2D numpy 数组)
    """
    import cv2
    import numpy as np

    h, w = image.shape[:2]
    if len(image.shape) == 2 or image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    seeds = cv2.ximgproc.createSuperpixelSEEDS(
        width=w, height=h, image_channels=3,
        num_superpixels=num_superpixels,
        num_levels=num_levels,
        prior=prior,
        histogram_bins=num_histogram_bins
    )

    seeds.iterate(image, num_iterations=10)
    labels = seeds.getLabels()
    return labels


def get_lsc_segments(image, n_segments=200, compactness=0.075):
    """
    使用 LSC 超像素算法替代 SLIC。
    - image: 输入图像（灰度或 RGB）
    - n_segments: 期望超像素数量（用于估算 region_size）
    - compactness: 空间与颜色的平衡，类似 SLIC 中的 compactness
    """
    h, w = image.shape[:2]
    image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image

    # ✅ region_size ≈ 图像宽度 / sqrt(n_segments)
    region_size = max(5, int(w / np.sqrt(n_segments)))  # 设置下限避免太小
    ratio = compactness  # 与 SLIC 中 compactness 类似

    lsc = cv2.ximgproc.createSuperpixelLSC(image_color, region_size=region_size, ratio=ratio)
    lsc.iterate(10)
    return lsc.getLabels()



def apply_grabcut(img, init_mask):
    """
    基于粗掩模构建 GrabCut 初始标签（明确前景 + 可能前景 + 背景），运行图割。
    - init_mask: uint8 二值掩模（你的聚类预测输出）
    """
    # 生成标签：背景(0)，可能前景(3)，明确前景(1)
    mask = np.full_like(init_mask, cv2.GC_BGD, dtype=np.uint8)

    sure_fg = binary_erosion(init_mask, disk(3)).astype(bool)     # 核心区域，FGD
    probable_fg = binary_dilation(init_mask, disk(5)).astype(bool)  # 外部可能区域，PR_FGD

    mask[probable_fg] = cv2.GC_PR_FGD
    mask[sure_fg] = cv2.GC_FGD

    # 图像需转为 3 通道
    norm_img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img_3ch = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2BGR)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)


    # GrabCut 执行
    cv2.grabCut(img_3ch, mask, None, bgd_model, fgd_model, 10, cv2.GC_INIT_WITH_MASK)

    # 得到优化结果
    result = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    return result


def build_grabcut_mask_from_superpixel_cluster(segments, label_map, target_label, adjacency):
    """
    构建 GrabCut 初始化掩膜：
    - 目标簇核心设为确定前景 (cv2.GC_FGD)
    - 边界超像素设为可能前景 (cv2.GC_PR_FGD)
    - 相邻一圈设为可能背景 (cv2.GC_PR_BGD)
    - 其他区域设为确定背景 (cv2.GC_BGD)

    参数：
    - segments: 超像素标签图
    - label_map: 聚类结果图，每个像素所属聚类簇
    - target_label: 当前选中的肺部簇标签
    - adjacency: get_adjacent_superpixels 返回结果
    """
    h, w = segments.shape
    mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)

    target_mask = (label_map == target_label)
    sp_labels = np.unique(segments[target_mask])
    sp_labels = set(sp_labels)

    pr_fg_labels = set()  # 边缘超像素（簇内，有邻居不属于簇）
    pr_bg_labels = set()  # 簇外，相邻一圈

    for label in sp_labels:
        neighbors = adjacency[label]
        outside = [n for n in neighbors if n not in sp_labels]
        if outside:
            pr_fg_labels.add(label)
            pr_bg_labels.update(outside)

    core_fg_labels = sp_labels - pr_fg_labels

    # 标注掩膜
    for label in core_fg_labels:
        mask[segments == label] = cv2.GC_FGD
    for label in pr_fg_labels:
        mask[segments == label] = cv2.GC_PR_FGD
    for label in pr_bg_labels:
        mask[segments == label] = cv2.GC_PR_BGD

    return mask





def compute_metrics(pred, true):
    tp = np.logical_and(pred == 1, true == 1).sum()
    tn = np.logical_and(pred == 0, true == 0).sum()
    fp = np.logical_and(pred == 1, true == 0).sum()
    fn = np.logical_and(pred == 0, true == 1).sum()

    iou = tp / (tp + fp + fn + 1e-6)
    specificity = tn / (tn + fp + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)

    return {
        'iou': iou,
        'specificity': specificity,
        'precision': precision,
        'recall': recall
    }

def compute_dice(pred, true):
    intersection = np.logical_and(pred, true).sum()
    return 2 * intersection / (pred.sum() + true.sum() + 1e-6)

def compute_iou(pred_mask, true_mask):
    intersection = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    return intersection / union if union != 0 else 1.0

def visualize_segmentation(image, segments, label_map, pred_mask, true_mask, save_path):
    # 确保输入图像是灰度 float 格式 [0, 1]
    if image.dtype != np.float32:
        image_norm = cv2.normalize(image.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
    else:
        image_norm = image

    # 1. SLIC 超像素边界图（分类前）
    slic_boundary = mark_boundaries(image_norm, segments, color=(1, 1, 0))  # 黄色边界
    slic_vis = (slic_boundary * 255).astype(np.uint8)

    # 2. 聚类伪彩色图（将聚类结果映射为彩色）
    cluster_norm = (label_map.astype(np.float32) / label_map.max() * 255).astype(np.uint8)
    label_map_vis = cv2.applyColorMap(cluster_norm, cv2.COLORMAP_JET)

    # 3. 预测 vs 真实 mask 叠加图
    true_mask_bin = (true_mask > 0).astype(np.uint8)
    pred_mask_bin = (pred_mask > 0).astype(np.uint8)
    overlap = np.logical_and(true_mask_bin, pred_mask_bin).astype(np.uint8)

    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = base.copy()
    overlay[pred_mask_bin == 1] = [0, 255, 0]    # Green - 预测
    overlay[true_mask_bin == 1] = [0, 0, 255]    # Red - 真实
    overlay[overlap == 1] = [0, 255, 255]        # Yellow - 相交

    # 拼图
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(slic_vis)
    axes[0].set_title('SLIC Boundaries')
    axes[0].axis('off')

    axes[1].imshow(label_map_vis)
    axes[1].set_title('Cluster Labels')
    axes[1].axis('off')

    axes[2].imshow(overlay)
    axes[2].set_title('True vs Pred Mask')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def get_adjacent_superpixels(segments):
    """计算每个超像素的邻接超像素列表"""
    from collections import defaultdict
    adjacency = defaultdict(set)
    h, w = segments.shape

    # 检查上下左右邻居
    for y in range(h):
        for x in range(w):
            current_label = segments[y, x]
            for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    neighbor_label = segments[ny, nx]
                    if neighbor_label != current_label:
                        adjacency[current_label].add(neighbor_label)
                        adjacency[neighbor_label].add(current_label)
    return adjacency



def oriented_gaussian_derivative(image, sigma=1.0, angle=0):
    rotated = rotate(image, angle, reshape=False, order=1)
    grad = sobel(rotated)  # 可换成 gaussian_gradient_magnitude
    restored = rotate(grad, -angle, reshape=False, order=1)
    return restored


import numpy as np
import cv2
import warnings
from skimage.segmentation import find_boundaries
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import skew
from skimage.filters import sobel

# ✅ OGD 辅助函数
def oriented_gaussian_derivative(image, sigma=1.0, angle=0):
    from scipy.ndimage import gaussian_filter
    angle_rad = np.deg2rad(angle)
    gx = gaussian_filter(image, sigma=sigma, order=[1, 0])
    gy = gaussian_filter(image, sigma=sigma, order=[0, 1])
    return np.cos(angle_rad) * gx + np.sin(angle_rad) * gy



def extract_superpixel_features(image, segments, glcm_distance=1, glcm_angle=0,
                                full_h=None, full_w=None, offset_x=0):
    features = []
    h, w = image.shape
    full_center = np.array([full_h, full_w]) / 2
    adjacency = get_adjacent_superpixels(segments)
    labels = np.unique(segments)
    label_to_index = {label: idx for idx, label in enumerate(labels)}

    mean_intensities = {}
    centroids = {}
    for label in labels:
        mask = (segments == label)
        mean_intensities[label] = np.mean(image[mask])
        centroids[label] = np.argwhere(mask).mean(axis=0)

    canny_edges = cv2.Canny((image * 255).astype(np.uint8), 100, 200)
    sobel_image = sobel(image)

    ogd_angles = [0, 45, 90, 135]
    ogd_maps = [oriented_gaussian_derivative(image, sigma=1.0, angle=a) for a in ogd_angles]

    base_features = []
    for label in labels:
        mask = (segments == label)
        area = np.sum(mask)
        pixel_vals = image[mask]
        mean_intensity = np.mean(pixel_vals)
        std_intensity = np.std(pixel_vals)
        boundary = find_boundaries(mask, mode='inner')
        perimeter = np.sum(boundary)
        perimeter_area_ratio = perimeter / area if area > 0 else 0
        centroid = centroids[label]
        global_centroid = np.array([centroid[0], centroid[1] + offset_x])
        center_dist = np.linalg.norm(global_centroid - full_center)
        boundary_ratio = perimeter / area if area > 0 else 0
        neighbors = list(adjacency.get(label, []))
        neighbor_count = len(neighbors)

        connected = 0
        total_possible = neighbor_count * (neighbor_count - 1) / 2 if neighbor_count >= 2 else 1
        for i in range(neighbor_count):
            for j in range(i + 1, neighbor_count):
                ni, nj = neighbors[i], neighbors[j]
                if ni in adjacency and nj in adjacency[ni]:
                    connected += 1
        clustering_coef = connected / total_possible if total_possible > 0 else 0

        glcm_features = [0] * 6
        try:
            patch = image.copy()
            patch[~mask] = 0
            patch_uint8 = patch.astype(np.uint8)
            glcm = graycomatrix(
                patch_uint8,
                distances=[glcm_distance],
                angles=[glcm_angle],
                levels=256,
                symmetric=True,
                normed=True
            )
            glcm_features = [
                graycoprops(glcm, p).mean() for p in
                ['contrast', 'correlation', 'energy', 'homogeneity', 'dissimilarity', 'ASM']
            ]
        except Exception:
            pass

        dc2_list = []
        ds2_list = []
        for n in neighbors:
            gray_diff = mean_intensities[label] - mean_intensities[n]
            spatial_diff = np.linalg.norm(centroid - centroids[n])
            dc2_list.append(gray_diff ** 2)
            ds2_list.append(spatial_diff ** 2)
        dc2 = np.mean(dc2_list) if dc2_list else 0
        ds2 = np.mean(ds2_list) if ds2_list else 1e-6
        region_size = np.sqrt(area)
        m_local = region_size * np.sqrt(dc2 / ds2) if ds2 > 0 else 0

        edge_vals = canny_edges[mask]
        edge_density = np.mean(edge_vals > 0)
        edge_strength = np.mean(edge_vals[edge_vals > 0]) if np.any(edge_vals > 0) else 0

        coords = np.argwhere(mask)
        if len(coords) >= 5:
            cov = np.cov(coords.T)
            eigvals = np.linalg.eigvalsh(cov)
            eigvals = np.sort(eigvals)
            elongation = np.sqrt(eigvals[1]) / np.sqrt(eigvals[0]) if eigvals[0] > 0 else 0
        else:
            elongation = 0

        if len(pixel_vals) >= 3 and np.std(pixel_vals) > 1e-5:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                intensity_skew = skew(pixel_vals)
        else:
            intensity_skew = 0

        mean_grad = np.mean(sobel_image[mask])
        min_border_dist = min(centroid[0], h - centroid[0], centroid[1], w - centroid[1])
        ogd_feats = [np.mean(ogd_map[mask]) for ogd_map in ogd_maps]
        neighbor_means = [mean_intensities[n] for n in neighbors] if neighbors else [mean_intensity]
        contrast_min = mean_intensity - np.min(neighbor_means)
        contrast_max = mean_intensity - np.max(neighbor_means)

        feature_vector = [
            mean_intensity, area, std_intensity, perimeter, perimeter_area_ratio, contrast_min, contrast_max,
            center_dist, boundary_ratio, neighbor_count, clustering_coef,
            *glcm_features, m_local, edge_density, edge_strength,
            elongation, intensity_skew, mean_grad, min_border_dist,
            *ogd_feats
        ]
        feature_vector = [0 if (np.isnan(x) or np.isinf(x)) else x for x in feature_vector]
        base_features.append(feature_vector)

    base_features = np.array(base_features)

    # ✅ 邻接增强
    selected_indices = [0, 3, 4, 5, 6, 7, 9, 21, 24, 26]
    enhanced_features = []

    for i, label in enumerate(labels):
        feats = []
        for idx in selected_indices:
            val = base_features[i][idx]
            neighbors = adjacency.get(label, [])
            neighbor_indices = [label_to_index[n] for n in neighbors if n in label_to_index]
            if neighbor_indices:
                neighbor_vals = base_features[neighbor_indices, idx]
                mean_val = np.mean(neighbor_vals)
                max_val = np.max(neighbor_vals)
                min_val = np.min(neighbor_vals)
            else:
                mean_val = max_val = min_val = val

            feats.extend([
                val, mean_val, max_val, min_val,
                mean_val - val, max_val - val, min_val - val
            ])
        enhanced_features.append(feats)
    # return base_features
    #
    return np.array(enhanced_features)
















def split_half(arr):
    mid = arr.shape[1] // 2
    return arr[:, :mid], arr[:, mid:]





def process_image(args):
    image_name, image_norm, mask_path, n_segments, n_clusters, trial_weights, glcm_distance, glcm_angle, compactness, use_background_filter = args
    left_weights = trial_weights
    right_weights = trial_weights

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot load mask: {mask_path}")
    true_mask_bin = (mask > 127).astype(np.uint8)

    left_img, right_img = split_half(image_norm)
    left_mask, right_mask = split_half(true_mask_bin)

    def process_half(img_half, mask_half, weights, is_left, gray_merge_threshold=1):
        base_name = os.path.splitext(os.path.basename(image_name))[0]


        # 1. SLIC 超像素划分
        segments = slic(img_half, n_segments=n_segments, compactness=compactness,
                        start_label=0, channel_axis=None, sigma=0)
        unique_labels = np.unique(segments)

        # 2. 特征提取
        raw_features = extract_superpixel_features(
            img_half, segments, glcm_distance, glcm_angle,
            full_h=image_norm.shape[0], full_w=image_norm.shape[1],
            offset_x=(0 if is_left else 112)
        )

        # 3. 特征缩放 + 权重
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(raw_features)
        combined_features = np.vstack([(scaled[:, i] * weights[i]) for i in range(len(weights))]).T

        # 4. 聚类
        clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        labels = clustering.fit_predict(combined_features)

        # 5. 构建 label_map
        label_map = np.full_like(segments, -1, dtype=np.int32)
        for i, label in enumerate(unique_labels):
            label_map[segments == label] = labels[i]

        # ✅ 6. 合并灰度相近的聚类簇
        # 计算每个聚类簇的平均灰度
        cluster_grays = {}
        for k in range(n_clusters):
            mask = (label_map == k)
            if mask.sum() > 0:
                cluster_grays[k] = img_half[mask].mean()
            else:
                cluster_grays[k] = None  # 空簇防报错

        # 建图：灰度差小于阈值的簇认为“连通”
        merge_graph = {k: set([k]) for k in range(n_clusters)}

        for i in range(n_clusters):
            for j in range(i + 1, n_clusters):
                if cluster_grays[i] is None or cluster_grays[j] is None:
                    continue
                if abs(cluster_grays[i] - cluster_grays[j]) < gray_merge_threshold:
                    merge_graph[i].add(j)
                    merge_graph[j].add(i)

        # 查并集连通分量 → 建立标签映射
        from collections import deque

        visited = set()
        label_remap = {}
        current_new_label = 0

        for k in range(n_clusters):
            if k in visited:
                continue
            queue = deque([k])
            group = set()
            while queue:
                node = queue.popleft()
                if node in visited:
                    continue
                visited.add(node)
                group.add(node)
                queue.extend(merge_graph[node] - visited)
            for old_label in group:
                label_remap[old_label] = current_new_label
            current_new_label += 1

        # 应用映射
        for old, new in label_remap.items():
            label_map[label_map == old] = new

        return label_map, segments

    # def process_half(img_half, mask_half, weights, is_left):
    #     base_name = os.path.splitext(os.path.basename(image_name))[0]
    #
    #     # 1. 超像素划分
    #     segments = slic(img_half, n_segments=n_segments, compactness=compactness,
    #                     start_label=0, channel_axis=None,sigma=0)
    #     unique_labels = np.unique(segments)
    #
    #     # 2. 提取特征（对所有超像素）
    #     raw_features = extract_superpixel_features(
    #         img_half, segments, glcm_distance, glcm_angle,
    #         full_h=image_norm.shape[0], full_w=image_norm.shape[1],
    #         offset_x=(0 if is_left else 112)
    #
    #     )
    #
    #     # 3. 特征缩放 + 权重加权
    #     scaler = MinMaxScaler()
    #     scaled = scaler.fit_transform(raw_features)
    #     combined_features = np.vstack([(scaled[:, i] * weights[i]) for i in range(len(weights))]).T
    #
    #     # 4. 聚类
    #     clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    #     labels = clustering.fit_predict(combined_features)
    #
    #     # 5. 构建 label map（直接按 segments 映射）
    #     label_map = np.full_like(segments, -1, dtype=np.int32)
    #     for i, label in enumerate(unique_labels):
    #         label_map[segments == label] = labels[i]
    #
    #     return label_map, segments

    # def process_half(img_half, mask_half, weights, is_left):
    #     base_name = os.path.splitext(os.path.basename(image_name))[0]
    #     segments = slic(img_half, n_segments=n_segments, compactness=compactness, start_label=0, channel_axis=None)
    #     unique_labels = np.unique(segments)
    #
    #     # ✅ 使用 Otsu 方法进行图像预分割
    #     otsu_thresh_val, otsu_mask = cv2.threshold((img_half * 255).astype(np.uint8), 0, 255,
    #                                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    #     otsu_mask = (otsu_mask > 0).astype(np.uint8)
    #
    #     valid_labels = []
    #     for label in unique_labels:
    #         sp_mask = (segments == label)
    #         intersection = np.logical_and(sp_mask, otsu_mask).sum()
    #         proportion = intersection / sp_mask.sum()
    #         if proportion > 0.1:  # ✅ 你可以调整这个阈值
    #             valid_labels.append(label)
    #
    #     raw_features_all = extract_superpixel_features(
    #         img_half, segments, glcm_distance, glcm_angle,
    #         full_h=image_norm.shape[0], full_w=image_norm.shape[1],
    #         offset_x=(0 if is_left else 112)
    #     )
    #
    #     label_index = {label: idx for idx, label in enumerate(np.unique(segments))}
    #     valid_indices = [label_index[l] for l in valid_labels]
    #     raw_features = raw_features_all[valid_indices]
    #
    #     scaler = MinMaxScaler()
    #     scaled = scaler.fit_transform(raw_features)
    #     combined_features = np.vstack([(scaled[:, i] * weights[i]) for i in range(len(weights))]).T
    #
    #     # ✅ 聚类
    #     clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    #     labels = clustering.fit_predict(combined_features)
    #
    #     label_map = np.full_like(segments, -1, dtype=np.int32)
    #     for i, label in enumerate(valid_labels):
    #         label_map[segments == label] = labels[i]
    #     label_map[label_map == -1] = labels.max() + 1
    #
    #     return label_map, segments



    left_label_map, left_segments = process_half(left_img, left_mask, left_weights, is_left=True)
    right_label_map, right_segments = process_half(right_img, right_mask, right_weights, is_left=False)

    h, w = image_norm.shape
    mid = w // 2
    combined_label_map = np.zeros((h, w), dtype=np.int32)
    combined_label_map[:, :mid] = left_label_map
    combined_label_map[:, mid:] = right_label_map + left_label_map.max() + 1

    def get_pred_mask(label_map, true_mask, n_clusters, segments, img_half):
            h, w = img_half.shape
            cx = w // 2  # 使用半图中心
            cy = h // 2

            mean_grays = {}
            centroid_dists = {}
            compact_ratios = {}

            for label in range(n_clusters):
                mask = (label_map == label)
                if np.sum(mask) == 0:
                    continue
                mean_gray = img_half[mask].mean()
                ys, xs = np.nonzero(mask)
                dist = np.mean(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2))

                mean_grays[label] = mean_gray
                centroid_dists[label] = dist
                area = np.sum(mask)
                perimeter = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                perimeter_len = sum(len(cnt) for cnt in perimeter)
                compact_ratios[label] = perimeter_len / area if area > 0 else float('inf')
            # ✅ 使用三阶段固定策略选择目标聚类标签

            target_label =select_lung_cluster_by_three_stage_with_otsu(
                centroid_dists,  # 中心性得分字典
                compact_ratios,  # 周长/面积比
                mean_grays  # 平均灰度
            )

            pred = (label_map == target_label).astype(np.uint8)
            # for _ in range(10):  # 两轮图割
            #     pred = apply_grabcut(img_half, pred)

            # 保留最大连通域（可选）
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
            if num_labels > 1:
                largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                pred = (labels == largest_label).astype(np.uint8)

            pred = binary_dilation(pred, disk(3)).astype(np.uint8)
            # for _ in range(20):  # 两轮图割
            #         pred = apply_grabcut(img_half, pred)

            pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, disk(7).astype(np.uint8))
            return pred






    # def get_pred_mask(label_map, true_mask, n_clusters, segments, img_half):
    #     # 1. 选出预测肺部簇
    #     scores = [np.logical_and(label_map == i, true_mask).sum() for i in range(n_clusters)]
    #     target_label = np.argmax(scores)
    #     pred = (label_map == target_label).astype(np.uint8)
    #
    #     # 2. 选最大连通区域（防止杂散）
    #     num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
    #     if num_labels > 1:
    #         largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    #         pred = (labels == largest_label).astype(np.uint8)
    #
    #     # ✅ 3. 模拟 Candemir 的“肺部模型 + 图割”方式
    #     # 当前 pred 视为“患者特异肺部模型”，用 GrabCut 精细化边界
    #     pred = binary_dilation(pred, disk(3)).astype(np.uint8)
    #
    #     # for _ in range(20):  # 两轮图割
    #     #     pred = apply_grabcut(img_half, pred)
    #     # 4. 最后再做一次连通区域过滤与形态学闭运算
    #     # num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
    #     # if num_labels > 1:
    #     #     largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    #     #     pred = (labels == largest_label).astype(np.uint8)
    #     #
    #     pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, disk(7).astype(np.uint8))
    #     return pred



    left_pred = get_pred_mask(left_label_map, left_mask, n_clusters, left_segments, left_img)
    right_pred = get_pred_mask(right_label_map, right_mask, n_clusters, right_segments, right_img)

    pred_mask = np.zeros_like(true_mask_bin, dtype=np.uint8)
    pred_mask[:, :mid] = left_pred
    pred_mask[:, mid:] = right_pred

    intersection = np.logical_and(pred_mask, true_mask_bin).sum()
    union = np.logical_or(pred_mask, true_mask_bin).sum()
    iou = intersection / union if union > 0 else 0.0

    return iou



def make_process_images_fn(preprocessed_images, image_list, mask_list,
                           n_segments=100, compactness=0.3,
                           distances=2, angles=0, use_background_filter=False,
                           cluster_candidates=[2, 3, 4, 5, 6]):
    def process_images_fn(trial_weights):
        all_ious = []

        for n_clusters in cluster_candidates:
            args_list = [
                (
                    img_name,
                    preprocessed_images[img_name],  # ✅ 使用缓存图像
                    os.path.join('masks', msk),
                    n_segments,
                    n_clusters,
                    trial_weights,
                    distances,
                    angles,
                    compactness,
                    use_background_filter
                )
                for img_name, msk in zip(image_list, mask_list)
            ]

            with Pool(cpu_count()) as pool:
                ious = list(tqdm(pool.imap(process_image, args_list),
                                 total=len(args_list),
                                 desc=f"[Eval Weights] n_clusters={n_clusters}"))
            all_ious.append(np.mean(ious))

        best_iou = max(all_ious)
        best_k = cluster_candidates[np.argmax(all_ious)]
        return best_iou, best_k

    return process_images_fn




def fine_tune_weights(
    fixed_weights, image_list, mask_list, preprocessed_images,
    process_image, n_segments, cluster_candidates,
    glcm_distance, glcm_angle, compactness, use_background_filter,
    max_delta=1.0, step=0.1
):
    """
    微调固定特征组合下的权重，以提升 IoU。
    接收完整图像信息和参数，在主流程中独立使用。
    """
    weights = fixed_weights[:]
    selected_indices = [i for i, w in enumerate(weights) if w > 0]
    history = []

    def evaluate(weights):
        all_ious = []
        for n_clusters in cluster_candidates:
            args_list = [
                (img_name,
                 preprocessed_images[img_name],
                 os.path.join('masks', msk),
                 n_segments,
                 n_clusters,
                 weights,
                 glcm_distance,
                 glcm_angle,
                 compactness,
                 use_background_filter)
                for img_name, msk in zip(image_list, mask_list)
            ]
            with Pool(cpu_count()) as pool:
                ious = list(tqdm(pool.imap(process_image, args_list), total=len(args_list),
                                 desc=f"[Tune] Clusters={n_clusters}"))
            all_ious.append(np.mean(ious))
        best_iou = max(all_ious)
        best_k = cluster_candidates[np.argmax(all_ious)]
        return best_iou, best_k

    # 初始评估
    best_iou, best_k = evaluate(weights)
    print(f"🚀 初始 IoU = {best_iou:.4f}, best_k = {best_k}")

    improved = True
    while improved:
        improved = False
        best_trial_iou = best_iou
        best_feature_idx = -1
        best_updated_weights = weights[:]
        best_trial_k = best_k

        for idx in selected_indices:
            original_w = weights[idx]
            trial_best_w = original_w
            trial_weights = weights[:]

            # ↑ 尝试增加
            w = original_w + step
            while w <= original_w + max_delta:
                trial_weights[idx] = w
                iou, k = evaluate(trial_weights)
                print(f"🔍 Feature {idx}, ↑ weight={w:.1f} → IoU={iou:.4f}, k={k}")
                if iou > best_trial_iou:
                    best_trial_iou = iou
                    trial_best_w = w
                    best_trial_k = k
                else:
                    break
                w += step

            # ↓ 如果不能提升，再尝试减少
            if trial_best_w == original_w:
                w = original_w - step
                while w >= max(0.0, original_w - max_delta):
                    trial_weights[idx] = w
                    iou, k = evaluate(trial_weights)
                    print(f"🔍 Feature {idx}, ↓ weight={w:.1f} → IoU={iou:.4f}, k={k}")
                    if iou > best_trial_iou:
                        best_trial_iou = iou
                        trial_best_w = w
                        best_trial_k = k
                    else:
                        break
                    w -= step

            # ✅ 如果找到更优权重
            if trial_best_w != original_w:
                temp_weights = weights[:]
                temp_weights[idx] = trial_best_w
                history.append({
                    'updated_feature': idx,
                    'from': original_w,
                    'to': trial_best_w,
                    'iou': best_trial_iou,
                    'best_n_clusters': best_trial_k
                })

                if best_trial_iou > best_iou:
                    best_iou = best_trial_iou
                    best_k = best_trial_k
                    best_feature_idx = idx
                    best_updated_weights = temp_weights[:]
                    improved = True

        if improved:
            weights = best_updated_weights
            print(f"✅ Updated feature {best_feature_idx}, new IoU = {best_iou:.4f}, best_k = {best_k}")
        else:
            print("🔁 No further improvement. Stopping.")

    return weights, best_iou, best_k, history






def fine_tune_weights_glcm_from_features(
    precomputed_data,
    process_image_from_features,
    cluster_candidates,
    initial_weights,
    max_rounds=20
):
    weights = initial_weights.copy()
    total_features = len(weights)
    history = []
    round_id = 0

    def evaluate_miou(weights):
        all_ious = []
        for n_clusters in cluster_candidates:
            args_list = [
                (precomputed_data[img_name], weights, n_clusters)
                for img_name in precomputed_data
            ]
            with Pool(cpu_count()) as pool:
                ious = list(tqdm(pool.imap(process_image_from_features, args_list),
                                 total=len(args_list),
                                 desc=f"[Tune] Clusters={n_clusters}"))
            all_ious.append(np.mean(ious))
        return max(all_ious)

    current_miou = evaluate_miou(weights)
    improved = True

    while improved and round_id < max_rounds:
        print(f"\n== Round {round_id}: Current mIoU = {current_miou:.4f} ==")
        improved = False
        best_miou = current_miou
        best_change = None

        for idx in range(total_features):
            deltas = [0.1] if weights[idx] == 0 else [-0.1, 0.1]

            for delta in deltas:
                original_value = weights[idx]
                new_value = np.clip(original_value + delta, 0.0, 3.0)
                if new_value == original_value:
                    continue  # ⛔️ 变化无效，跳过

                temp_weights = weights.copy()
                temp_weights[idx] = new_value
                trial_miou = evaluate_miou(temp_weights)

                print(f"  [Try] Feature {idx:<2} {'+' if delta > 0 else '-'}0.1 → mIoU = {trial_miou:.4f}")

                history.append({
                    'round': round_id,
                    'feature': idx,
                    'delta': delta,
                    'miou': trial_miou
                })

                if trial_miou > best_miou:
                    best_miou = trial_miou
                    best_change = (idx, delta)
                    improved = True

        if improved and best_change:
            idx, delta = best_change
            weights[idx] = np.clip(weights[idx] + delta, 0.0, 3.0)
            current_miou = best_miou
            print(f"✅ Updated Feature {idx} by {delta:+} → New mIoU = {current_miou:.4f}")
        else:
            print("🔁 No further improvement. Stopping.")
            break

        round_id += 1

    return weights, current_miou, history





def get_adjacency(segments):


    adjacency = defaultdict(set)
    boundaries = find_boundaries(segments, mode='outer')
    h, w = segments.shape

    for y in range(h):
        for x in range(w):
            if boundaries[y, x]:
                label = segments[y, x]
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            neighbor = segments[ny, nx]
                            if neighbor != label:
                                adjacency[label].add(neighbor)
    return {k: list(v) for k, v in adjacency.items()}



def select_lung_cluster_by_three_stage_fixed(centroid_dists, compact_ratios, mean_grays,
                                              top_k1=3, top_k2=2, top_k3=1):
    # 所有标签
    labels = list(centroid_dists.keys())

    # 第一步：根据中心距离（越小越靠中心）选出 top_k1 个
    if len(labels) > top_k1:
        top_k1_labels = sorted(labels, key=lambda lbl: centroid_dists[lbl])[:top_k1]
    else:
        top_k1_labels = labels

    # 第二步：在 top_k1_labels 中根据规则性（compact_ratios，越小越规则）选出 top_k2 个
    if len(top_k1_labels) > top_k2:
        top_k2_labels = sorted(top_k1_labels, key=lambda lbl: compact_ratios[lbl])[:top_k2]
    else:
        top_k2_labels = top_k1_labels

    # 第三步：在 top_k2_labels 中根据灰度（mean_grays，越小越像肺）选出 top_k3 个
    if len(top_k2_labels) > top_k3:
        top_k3_labels = sorted(top_k2_labels, key=lambda lbl: mean_grays[lbl])[:top_k3]
    else:
        top_k3_labels = top_k2_labels

    return top_k3_labels[0]




def save_cluster_label_map(label_map, save_path, title=None):
    """
    将 label_map 每个聚类类别可视化为不同颜色，并保存为图片。

    Args:
        label_map (ndarray): 聚类标签图（每个像素或超像素标签）。
        save_path (str): 保存图像的完整路径（含文件名）。
        title (str): 可选的标题，会作为图像标题。
    """
    n_clusters = label_map.max() + 1
    colormap = plt.get_cmap('tab20', n_clusters)
    color_label_map = colormap(label_map / n_clusters)  # 转为 RGBA

    plt.figure(figsize=(6, 6))
    plt.imshow(color_label_map)
    plt.axis('off')
    if title:
        plt.title(title)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()


def apply_grabcut_safe(img, init_mask, iterations=10):
    """
    安全版本：仅在掩膜中包含明确前景和背景时执行 GrabCut。
    """
    img_3ch = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    mask = np.full_like(init_mask, cv2.GC_PR_BGD, dtype=np.uint8)

    # 前景与可能前景
    sure_fg = binary_erosion(init_mask, disk(3)).astype(bool)
    probable_fg = binary_dilation(init_mask, disk(5)).astype(bool)

    mask[probable_fg] = cv2.GC_PR_FGD
    mask[sure_fg] = cv2.GC_FGD

    # 确保前景和背景都存在
    unique_vals = np.unique(mask)
    if not (cv2.GC_BGD in unique_vals and cv2.GC_FGD in unique_vals):
        return init_mask  # 跳过 GrabCut，返回原始掩膜

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_3ch, mask, None, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_MASK)

    result_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    return result_mask


def process_image_from_features(args):
    data, weights, n_clusters, img_name = args

    def run_half(masks_half, segments, features, weights, img_half, n_clusters, is_left, img_name):
        # Step 1: 特征缩放 + 加权
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(features)
        combined = np.vstack([(scaled[:, i] * weights[i]) for i in range(len(weights))]).T

        # Step 2: 聚类
        clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        labels = clustering.fit_predict(combined)

        # Step 3: 生成 label_map
        label_map = np.full_like(segments, -1, dtype=np.int32)
        for i, label in enumerate(np.unique(segments)):
            label_map[segments == label] = labels[i]

        side = 'left' if is_left else 'right'
        save_path = f"cluster_visuals/{img_name}_{side}_cluster.png"
        save_cluster_label_map(label_map, save_path)


        # Step 4: 提取灰度和中心距离
        h, w = img_half.shape
        cx, cy = w // 2, h // 2
        img_h, img_w = img_half.shape


        mean_grays = {}
        avg_dists = {}  # 平均距离
        min_dists = {}  # 最小距离
        edge_border_ratio= {}
        compact_ratios= {}

        for label in range(n_clusters):
            mask = (label_map == label)
            if np.sum(mask) == 0:
                continue
            ys, xs = np.nonzero(mask)
            dists = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
            avg_dists[label] = np.mean(dists)
            min_dists[label] = np.min(dists)
            mask = (label_map == label)
            if np.sum(mask) == 0:
                continue
            mean_grays[label] = img_half[mask].mean()
            ys, xs = np.nonzero(mask)

            area = np.sum(mask)


            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perimeter_len = sum(len(cnt) for cnt in contours)
            edge_pixels = (
                    (xs == 0) | (xs == img_w - 1) | (ys == 0) | (ys == img_h - 1)
            )
            border_contact_ratio = np.sum(edge_pixels) / len(xs)
            edge_border_ratio[label] = border_contact_ratio
            compact_ratios[label] = perimeter_len / area if area > 0 else float('inf')


        # ✅ 规则预测标签（基于选择策略）
        target_label = select_lung_cluster_with_dual_constraint(
            mean_grays=mean_grays,
            min_dists=min_dists,
            compact_ratios=compact_ratios,
            edge_border_ratio=edge_border_ratio,
            max_k1=4,
            top_dist_rank=2,
            top_compact_rank=2,
            edge_thresh=0.0001
        )
        pred = (label_map == target_label).astype(np.uint8)






        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            pred = (labels == largest_label).astype(np.uint8)


        edge_mask = np.zeros_like(pred, dtype=bool)
        edge_mask[0, :] = True
        edge_mask[-1, :] = True
        edge_mask[:, 0] = True
        edge_mask[:, -1] = True
        edge_sps = np.unique(segments[edge_mask])
        for sp in edge_sps:
            pred[segments == sp] = 0
        pred = binary_dilation(pred, disk(3)).astype(np.uint8)

        for _ in range(15):  # 两轮图割
            pred = apply_grabcut(img_half, pred)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            pred = (labels == largest_label).astype(np.uint8)
        #
        pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, disk(7).astype(np.uint8))
        return pred



    left_pred = run_half(data['left_masks'], data['segments_left'], data['features_left'],
                         weights, data['left_img'], n_clusters, is_left=True, img_name=img_name)

    right_pred = run_half(data['right_masks'], data['segments_right'], data['features_right'],
                          weights, data['right_img'], n_clusters, is_left=False, img_name=img_name)

    h, w = data['left_img'].shape[0], data['left_img'].shape[1] + data['right_img'].shape[1]
    pred_masks = np.zeros((h, w), dtype=np.uint8)
    pred_masks[:, :w//2] = left_pred
    pred_masks[:, w//2:] = right_pred

    true_masks = np.zeros_like(pred_masks)
    true_masks[:, :w//2] = data['left_masks']
    true_masks[:, w//2:] = data['right_masks']

    intersection = np.logical_and(pred_masks, true_masks).sum()
    union = np.logical_or(pred_masks, true_masks).sum()
    iou = intersection / union if union > 0 else 0.0
    metrics = compute_metrics(pred_masks, true_masks)
    return metrics





def process_single_image(args):
    import os
    img_name, image, masks_dir, n_segments, compactness, glcm_distance, glcm_angle,  cache_dir = args

    npz_path = os.path.join(cache_dir, f"{os.path.splitext(img_name)[0]}.npz")
    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        return img_name, {
            'left_img': data['left_img'],
            'right_img': data['right_img'],
            'left_masks': data['masks_left'],
            'right_masks': data['masks_right'],
            'segments_left': data['segments_left'],
            'segments_right': data['segments_right'],
            'adjacency_left': data['adjacency_left'].item(),
            'adjacency_right': data['adjacency_right'].item(),
            'features_left': data['features_left'],
            'features_right': data['features_right']
        }


    masks_path = os.path.join(masks_dir, os.path.splitext(img_name)[0] + ".png")

    masks = cv2.imread(masks_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)


    if masks is None:
        return None
    masks = (masks > 127).astype(np.uint8)

    h, w = image.shape
    left_img, right_img = image[:, :w // 2], image[:, w // 2:]
    left_masks, right_masks = masks[:, :w // 2], masks[:, w // 2:]






    segments_left = slic(left_img, n_segments=n_segments, compactness=compactness, start_label=0, channel_axis=None)
    segments_right = slic(right_img, n_segments=n_segments, compactness=compactness, start_label=0, channel_axis=None)



    # 接下去提取特征
    features_left = extract_superpixel_features(left_img, segments_left, glcm_distance, glcm_angle, full_h=h, full_w=w,
                                                offset_x=0)
    features_right = extract_superpixel_features(right_img, segments_right, glcm_distance, glcm_angle, full_h=h,
                                                 full_w=w, offset_x=w // 2)

    adjacency_left = get_adjacency(segments_left)
    adjacency_right = get_adjacency(segments_right)

    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(npz_path,
                        left_img=left_img, right_img=right_img,
                        masks_left=left_masks, masks_right=right_masks,
                        segments_left=segments_left, segments_right=segments_right,
                        features_left=features_left, features_right=features_right,
                        adjacency_left=adjacency_left, adjacency_right=adjacency_right)

    return img_name, {
        'left_img': left_img, 'right_img': right_img,
        'left_masks': left_masks, 'right_masks': right_masks,
        'segments_left': segments_left, 'segments_right': segments_right,
        'features_left': features_left, 'features_right': features_right,
        'adjacency_left': adjacency_left, 'adjacency_right': adjacency_right
    }


def simulate_precomputed_data(image_list, preprocessed_images, masks_dir,
                              n_segments, compactness, glcm_distance, glcm_angle,
                              cache_dir='cached_features'):
    os.makedirs(cache_dir, exist_ok=True)

    args_list = [
        (img_name, preprocessed_images[img_name], masks_dir,
         n_segments, compactness, glcm_distance, glcm_angle, cache_dir)
        for img_name in image_list if img_name in preprocessed_images
    ]

    precomputed_data = {}
    with Pool(cpu_count()) as pool:
        for result in tqdm(pool.imap(process_single_image, args_list), total=len(args_list), desc="Precomputing + Caching"):
            if result is not None:
                img_name, data = result
                precomputed_data[img_name] = data

    return precomputed_data

















def select_lung_cluster_by_two_stage_fixed(centroid_dists, mean_grays, top_k=3):
    # 所有标签
    labels = list(mean_grays.keys())

    # 第一步：根据灰度均值（越小越像肺）选出 top_k 个
    if len(labels) > top_k:
        top_k_labels = sorted(labels, key=lambda lbl: mean_grays[lbl])[:top_k]
    else:
        top_k_labels = labels

    # 第二步：从中选出到图像中心距离最近的簇
    selected_label = min(top_k_labels, key=lambda lbl: centroid_dists[lbl])

    return selected_label


def select_lung_cluster_by_three_stage_fixed(mean_grays, areas,
                                              avg_dists, min_dists,
                                              top_k1=4, top_k2=2):
    """
    三阶段簇选择（灰度最小 → 平均距离最小 → 最小距离最小）：
    1. 选灰度均值最小的 top_k1 个；
    2. 从中选平均距离最小的 top_k2 个；
    3. 最后从中选最小距离最小的 1 个作为最终预测。
    """
    labels = list(mean_grays.keys())

    # 第一步：灰度均值最小
    if len(labels) > top_k1:
        top1 = sorted(labels, key=lambda lbl: mean_grays[lbl])[:top_k1]
    else:
        top1 = labels

    # 第二步：平均距离最小
    if len(top1) > top_k2:
        top2 = sorted(top1, key=lambda lbl: avg_dists[lbl])[:top_k2]
    else:
        top2 = top1

    # 第三步：最小距离最小
    selected_label = min(top2, key=lambda lbl: min_dists[lbl])

    return selected_label




def select_lung_cluster_with_dual_constraint(mean_grays, min_dists, compact_ratios, edge_border_ratio,
                                             max_k1=6,
                                             top_dist_rank=3,
                                             top_compact_rank=3,
                                             edge_thresh=0.2):
    """
    自适应两阶段簇选择（灰度 + 中心性 + 规则性 + 边界比例 + 次选）：
    1. 灰度最小的前 k1 个簇；
    2. 从中找 min_dists 最小的 → 候选 A；
    3. 若 A ∈ 全局 min_dists 前 top_dist_rank → 进入 Step 5；
    4. 否则继续增大 k1；
    5. 若 A 满足规则性最强 + 边界比例低 → ✅返回；
    6. 否则尝试次小 min_dists 的候选 B，若 B 同时满足 Step 3 + Step 5 条件则返回；
    7. 否则最终返回 A（保底）。
    """
    labels = list(mean_grays.keys())

    sorted_by_dist_global = sorted(labels, key=lambda lbl: min_dists[lbl])
    sorted_by_compact_global = sorted(labels, key=lambda lbl: compact_ratios[lbl])
    top_dist_set = set(sorted_by_dist_global[:top_dist_rank])
    top_compact_set = set(sorted_by_compact_global[:top_compact_rank])

    for k1 in range(3, max_k1 + 1):
        top_k1 = sorted(labels, key=lambda lbl: mean_grays[lbl])[:k1]
        sorted_by_dist_k1 = sorted(top_k1, key=lambda lbl: min_dists[lbl])
        candidate_a = sorted_by_dist_k1[0]

        if candidate_a in top_dist_set:
            # ✅ Step 5a: 同时满足规则性强 + 边界接触比例小
            if (candidate_a in top_compact_set) and (edge_border_ratio[candidate_a] < edge_thresh):
                return candidate_a

            # Step 6: 次选候选 B
            if len(sorted_by_dist_k1) > 1:
                candidate_b = sorted_by_dist_k1[1]
                if (candidate_b in top_dist_set and
                    candidate_b in top_compact_set and
                    edge_border_ratio[candidate_b] < edge_thresh):
                    return candidate_b

            # Step 7: 保底返回 A
            return candidate_a

    return candidate_a


def evaluate_and_compare_selection(segments, features, weights, img_half, mask_half,
                                   n_clusters, is_left, image_name):
    """
    比较规则选簇 vs 真实掩膜选簇：
    - 返回 pred_iou（规则选出的掩膜 vs 真掩膜）
    - 返回 true_iou（真实标签掩膜 vs 真掩膜）
    - 返回是否选对、图像名
    """

    # 聚类准备
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features)
    combined = np.vstack([(scaled[:, i] * weights[i]) for i in range(len(weights))]).T

    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    labels = clustering.fit_predict(combined)

    # clustering = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    # labels = clustering.fit_predict(combined)

    label_map = np.full_like(segments, -1, dtype=np.int32)
    for i, label in enumerate(np.unique(segments)):
        label_map[segments == label] = labels[i]

    # 图像中心
    h, w = img_half.shape
    cx, cy = w // 2, h // 2

    img_h, img_w = img_half.shape

    # 特征提取
    mean_grays = {}
    centroid_dists = {}
    compact_ratios = {}
    areas = {}
    avg_dists = {}  # 平均距离
    min_dists = {}  # 最小距离
    edge_border_ratio= {}

    for label in range(n_clusters):
        mask = (label_map == label)
        if np.sum(mask) == 0:
            continue
        ys, xs = np.nonzero(mask)
        dists = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        avg_dists[label] = np.mean(dists)
        min_dists[label] = np.min(dists)
        mask = (label_map == label)
        if np.sum(mask) == 0:
            continue
        mean_grays[label] = img_half[mask].mean()
        ys, xs = np.nonzero(mask)

        area = np.sum(mask)
        areas[label] = area

        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter_len = sum(len(cnt) for cnt in contours)
        compact_ratios[label] = perimeter_len / area if area > 0 else float('inf')
        edge_pixels = (
                (xs == 0) | (xs == img_w - 1) | (ys == 0) | (ys == img_h - 1)
        )
        border_contact_ratio = np.sum(edge_pixels) / len(xs)
        edge_border_ratio[label] = border_contact_ratio

    # ✅ 规则预测标签（基于选择策略）
    pred_label = select_lung_cluster_with_dual_constraint(
        mean_grays=mean_grays,
        min_dists=min_dists,
        compact_ratios=compact_ratios,
        edge_border_ratio=edge_border_ratio,
        max_k1=6,
        top_dist_rank=2,
        top_compact_rank=3,
        edge_thresh=1
    )
    # ✅ 真实掩膜标签
    scores = [np.logical_and(label_map == i, mask_half).sum() for i in range(n_clusters)]
    true_label = np.argmax(scores)

    pred_mask = (label_map == pred_label).astype(np.uint8)
    true_mask = (label_map == true_label).astype(np.uint8)

    # IoU 分别计算
    pred_iou = np.logical_and(pred_mask, mask_half).sum() / np.logical_or(pred_mask, mask_half).sum()
    true_iou = np.logical_and(true_mask, mask_half).sum() / np.logical_or(true_mask, mask_half).sum()

    correct = pred_label == true_label
    status = "✅" if correct else "❌"

    print(f"{status} {image_name:<20s} | TrueLabel: {true_label} | PredLabel: {pred_label} | "
          f"Pred-IoU: {pred_iou:.4f} | True-IoU: {true_iou:.4f}")

    return pred_iou, correct, image_name


def evaluate_selection_on_dataset(precomputed_data, image_list, weights, n_clusters=6):
    wrong_images = []
    all_ious = []

    for img_name in tqdm(image_list, desc="Evaluating on dataset"):
        if img_name not in precomputed_data:
            continue
        data = precomputed_data[img_name]

        for is_left in [True, False]:
            segments = data['segments_left'] if is_left else data['segments_right']
            features = data['features_left'] if is_left else data['features_right']
            img_half = data['left_img'] if is_left else data['right_img']
            mask_half = data['left_masks'] if is_left else data['right_masks']

            iou, correct, name = evaluate_and_compare_selection(
                segments, features, weights, img_half, mask_half,
                n_clusters=n_clusters, is_left=is_left,
                image_name=img_name + ("_L" if is_left else "_R")
            )

            all_ious.append(iou)
            if not correct:
                wrong_images.append(name)

    print(f"\n📊 平均 IoU: {np.mean(all_ious):.4f}")
    print(f"❌ 错误选择数量: {len(wrong_images)}")
    if wrong_images:
        print("错误图像列表:")
        for w in wrong_images:
            print(" -", w)

    return all_ious, wrong_images


def run_single_image_test(cxr_dir, mask_dir, image_name, fixed_weights,
                          n_segments=100, compactness=0.3,
                          glcm_distance=2, glcm_angle=0,
                          cluster_candidates=[6],
                          enable_denoise=True, denoise_method='gaussian'):
    start_time = time.time()
    print(f"🧪 Testing on single image: {image_name}")

    # 读取并预处理图像
    img_path = os.path.join(cxr_dir, image_name)
    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)

    if enable_denoise:
        if denoise_method == 'gaussian':
            image = cv2.GaussianBlur(image, (5, 5), 0)
        elif denoise_method == 'median':
            image = cv2.medianBlur(image.astype(np.uint8), 5).astype(np.float32)

    preprocessed_images = {image_name: image}
    image_list = [image_name]
    mask_list = [image_name]
    cache_dir = 'cached_features_single'

    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)

    # 提取特征
    precomputed_data = simulate_precomputed_data(
        image_list=image_list,
        preprocessed_images=preprocessed_images,
        masks_dir=mask_dir,
        n_segments=n_segments,
        compactness=compactness,
        glcm_distance=glcm_distance,
        glcm_angle=glcm_angle,
        cache_dir=cache_dir
    )

    # 构建处理函数
    process_images_fn = make_process_images_fn(
        preprocessed_images=preprocessed_images,
        image_list=image_list,
        mask_list=mask_list,
        n_segments=n_segments,
        compactness=compactness,
        distances=glcm_distance,
        angles=glcm_angle,
        use_background_filter=False,
        cluster_candidates=cluster_candidates
    )

    for n_clusters in cluster_candidates:
        args = (precomputed_data[image_name], fixed_weights, n_clusters, image_name)
        result = process_image_from_features(args)

        print(f"\n🎯 Cluster: {n_clusters}")
        print(f"IoU:         {result['iou']:.4f}")
        print(f"Dice:        {result['dice']:.4f}")
        print(f"Precision:   {result['precision']:.4f}")
        print(f"Recall:      {result['recall']:.4f}")
        print(f"Specificity: {result['specificity']:.4f}")

    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)

    print(f"\n✅ Done in {time.time() - start_time:.2f} seconds")





if __name__ == '__main__':
    import os
    import numpy as np
    from multiprocessing import Pool, cpu_count
    from tqdm import tqdm
    import csv
    import time

    start_time = time.time()

    # 参数设置
    distances = [2]
    angles = [0]
    glcm_distance = distances[0]
    glcm_angle = angles[0]
    n_segments = 100
    compactness = 0.3
    ogd_sigma = 1.0
    use_background_filter = False
    cluster_candidates = [6]
      # 填入你的特征组合权重


    cxr_dir = 'splitted_cxr0/val/images'
    mask_dir = 'splitted_cxr0/val/masks'

    cache_dir = 'cached_features'
    output_dir = 'greedy_results_from_features'
    os.makedirs(output_dir, exist_ok=True)
    enable_denoise = True  # 👈 控制是否启用降噪
    denoise_method = 'gaussian'#'gaussian' 或 'median'

    fixed_weights = [
        1, 0,  0,  1, 1,   1, 1,
        1, 0,  0,  0, 0,   0, 0,
        0, 0,  0.1,0, 0,   0.1,0,
        0, 0,  0,  0, 0,   0, 1,
        1, 0,  0,  0, 0,   0, 0,
        1, 0,  0,  1, 1,   1, 1,
        0, 1,  0,  0, 0,   0, 0,
        1, 0,  0,  0, 0,   0, 0.1,
        1, 1,  0,  0, 0,   0, 0,
        1, 0.1,0,  0, 0.1, 0, 0
    ]


    cache_dir = 'cached_features'
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
        print(f"[Info] Cache directory '{cache_dir}' cleared.")


    image_list = sorted([f for f in os.listdir(cxr_dir) if f.endswith('.png')])
    mask_list = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    assert len(image_list) == len(mask_list)


    preprocessed_images = {}
    for img_name in image_list:
        img_path = os.path.join(cxr_dir, img_name)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        preprocessed_images[img_name] = image

        if enable_denoise:
            if denoise_method == 'gaussian':
                image = cv2.GaussianBlur(image, (5, 5), 0)
            elif denoise_method == 'median':
                image = cv2.medianBlur(image.astype(np.uint8), 5).astype(np.float32)

        preprocessed_images[img_name] = image



    # 提取 + 缓存超像素特征等
    precomputed_data = simulate_precomputed_data(
        image_list=image_list,
        preprocessed_images=preprocessed_images,
        masks_dir=mask_dir,
        n_segments=n_segments,
        compactness=compactness,
        glcm_distance=glcm_distance,
        glcm_angle=glcm_angle,

        cache_dir=cache_dir
    )

    process_images_fn = make_process_images_fn(
        preprocessed_images=preprocessed_images,
        image_list=image_list,
        mask_list=mask_list,
        n_segments=100,
        compactness=0.3,
        distances=2,
        angles=0,
        use_background_filter=False,
        cluster_candidates=[2, 3, 4, 5, 6]
    )

    # 固定特征权重 + 多聚类数评估
    results = []

    for n_clusters in cluster_candidates:
        args_list = [
            (precomputed_data[img_name], fixed_weights, n_clusters, img_name)
            for img_name in image_list if img_name in precomputed_data
        ]
        with Pool(cpu_count()) as pool:
            metrics_list = list(tqdm(pool.imap(process_image_from_features, args_list), total=len(args_list)))

        # 计算各指标的平均值
        mean_iou = np.mean([m['iou'] for m in metrics_list])
        mean_precision = np.mean([m['precision'] for m in metrics_list])
        mean_recall = np.mean([m['recall'] for m in metrics_list])
        mean_specificity = np.mean([m['specificity'] for m in metrics_list])

        print(f"\n== n_clusters = {n_clusters} ==")
        print(f"Mean IoU: {mean_iou:.4f}")
        print(f"Mean Precision: {mean_precision:.4f}")
        print(f"Mean Recall: {mean_recall:.4f}")
        print(f"Mean Specificity: {mean_specificity:.4f}")
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
        print(f"✅ 已删除缓存目录：{cache_dir}")
    else:
        print(f"⚠️ 缓存目录不存在：{cache_dir}")

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"\n✅ Total execution time: {elapsed_time:.2f} seconds")



if os.path.exists(cache_dir):
    shutil.rmtree(cache_dir)
    print(f"✅ 已删除缓存目录：{cache_dir}")
else:
    print(f"⚠️ 缓存目录不存在：{cache_dir}")



end_time = time.time()
elapsed_time = end_time - start_time
print(f"\n✅ Total execution time: {elapsed_time:.2f} seconds")



