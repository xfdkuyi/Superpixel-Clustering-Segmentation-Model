import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
from skimage.segmentation import slic, mark_boundaries
from skimage.morphology import binary_dilation, disk
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import MinMaxScaler
from skimage.feature import graycomatrix, graycoprops
from multiprocessing import Pool, cpu_count
from skimage.segmentation import find_boundaries
from skimage.feature import hog

from scipy.ndimage import gaussian_filter, sobel, rotate


from collections import defaultdict
from skimage.segmentation import find_boundaries
import tifffile as tiff
import numpy as np
import cv2
import shutil
from skimage.segmentation import find_boundaries
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import skew
from skimage.filters import sobel
from scipy.ndimage import gaussian_filter
import warnings

def compute_iou(pred_masks, true_masks):
    intersection = np.logical_and(pred_masks, true_masks).sum()
    union = np.logical_or(pred_masks, true_masks).sum()
    return intersection / union if union != 0 else 1.0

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




# ✅ OGD 辅助函数
def oriented_gaussian_derivative(image, sigma=1.0, angle=0):

    angle_rad = np.deg2rad(angle)
    gx = gaussian_filter(image, sigma=sigma, order=[1, 0])
    gy = gaussian_filter(image, sigma=sigma, order=[0, 1])
    return np.cos(angle_rad) * gx + np.sin(angle_rad) * gy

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

def extract_superpixel_features(image, segments, glcm_distance=1, glcm_angle=0,
                                full_h=None, full_w=None, offset_x=0,ogd_sigma=1):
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
    ogd_maps = [oriented_gaussian_derivative(image, sigma=ogd_sigma, angle=a) for a in ogd_angles]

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
            mean_intensity, area, std_intensity, perimeter, perimeter_area_ratio,
            contrast_min, contrast_max,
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
    return base_features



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


def get_seeds_segments(image, n_segments=200, num_levels=4, prior=2, num_histogram_bins=5):
    """
    使用 SEEDS 超像素算法生成分割标签。
    - image: 输入图像（灰度或 RGB）
    - n_segments: 期望超像素数量（仅用于估算初始 grid）
    - num_levels: 图像金字塔层数（控制分辨率）
    - prior: 颜色空间先验，越高代表越重视颜色
    - num_histogram_bins: 每通道直方图的 bin 数
    """
    h, w = image.shape[:2]
    image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image

    # ✅ 估算初始网格大小（列数和行数）
    approx_region_area = (h * w) / n_segments
    region_size = int(np.sqrt(approx_region_area))
    grid_cols = max(1, w // region_size)
    grid_rows = max(1, h // region_size)

    seeds = cv2.ximgproc.createSuperpixelSEEDS(
        w, h, image_color.shape[2], grid_cols, grid_rows,
        num_levels, prior, num_histogram_bins
    )
    seeds.iterate(image_color, 10)
    return seeds.getLabels()


def process_image_from_features(args):
    data, weights, n_clusters = args



    def run_half(masks_half, segments, features, weights, img_half, n_clusters, is_left):
        # Step 1: 特征缩放 + 加权
        h, w = img_half.shape
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(features)
        combined = np.vstack([(scaled[:, i] * weights[i]) for i in range(len(weights))]).T

        # Step 2: 聚类
        clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        labels = clustering.fit_predict(combined)

        # Step 3: 构造 label_map（每个超像素分配聚类标签）
        label_map = np.full_like(segments, -1, dtype=np.int32)
        unique_sps = np.unique(segments)
        for i, sp_label in enumerate(unique_sps):
            label_map[segments == sp_label] = labels[i]
        # Step 4: 可视化聚类结果
        # side = 'left' if is_left else 'right'
        # save_path = f"cluster_visuals/{img_name}_{side}_cluster.png"
        # save_cluster_label_map(label_map, save_path)

        # Step 5: 构造簇评分所需指标
        cx, cy = w // 2, h // 2
        mean_grays = {}
        avg_dists = {}
        min_dists = {}
        edge_border_ratio = {}
        compact_ratios = {}

        for label in range(n_clusters):
            mask = (label_map == label)
            if np.sum(mask) == 0:
                continue
            ys, xs = np.nonzero(mask)
            dists = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
            avg_dists[label] = np.mean(dists)
            min_dists[label] = np.min(dists)
            mean_grays[label] = img_half[mask].mean()
            area = np.sum(mask)

            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perimeter_len = sum(len(cnt) for cnt in contours)
            edge_pixels = (
                    (xs == 0) | (xs == w - 1) | (ys == 0) | (ys == h - 1)
            )
            border_contact_ratio = np.sum(edge_pixels) / len(xs)
            edge_border_ratio[label] = border_contact_ratio
            compact_ratios[label] = perimeter_len / area if area > 0 else float('inf')

        # Step 6: 使用打分函数选择最佳簇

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

        # # Step 7: 构造掩膜（预测）并剔除边缘超像素
        pred = (label_map == target_label).astype(np.uint8)


        # 后处理
        num_labels, conn_labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            pred = (conn_labels == largest_label).astype(np.uint8)

        pred = binary_dilation(pred, disk(3)).astype(np.uint8)


        return pred

    left_pred = run_half(data['left_masks'], data['segments_left'], data['features_left'],
                         weights, data['left_img'], n_clusters, is_left=True)

    right_pred = run_half(data['right_masks'], data['segments_right'], data['features_right'],
                          weights, data['right_img'], n_clusters, is_left=False)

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
    # return iou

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


def process_single_image(args):
    import os
    img_name, image, masks_dir, n_segments, compactness, glcm_distance, glcm_angle, ogd_sigma, cache_dir = args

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

    features_left = extract_superpixel_features(left_img, segments_left, glcm_distance, glcm_angle, full_h=h, full_w=w,
                                                offset_x=0, ogd_sigma=ogd_sigma)
    features_right = extract_superpixel_features(right_img, segments_right, glcm_distance, glcm_angle, full_h=h,
                                                 full_w=w, offset_x=w // 2, ogd_sigma=ogd_sigma)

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
                              n_segments, compactness, glcm_distance, glcm_angle, ogd_sigma,
                              cache_dir='cached_features'):
    os.makedirs(cache_dir, exist_ok=True)

    args_list = [
        (img_name, preprocessed_images[img_name], masks_dir,
         n_segments, compactness, glcm_distance, glcm_angle, ogd_sigma, cache_dir)
        for img_name in image_list if img_name in preprocessed_images
    ]

    precomputed_data = {}
    with Pool(cpu_count()) as pool:
        for result in tqdm(pool.imap(process_single_image, args_list), total=len(args_list), desc="Precomputing + Caching"):
            if result is not None:
                img_name, data = result
                precomputed_data[img_name] = data

    return precomputed_data









def glcm_greedy_selection(cxr2_dir, masks_dir, n_segments=200, cluster_candidates=[2, 3, 4, 5, 6],
                          max_iter=10, glcm_distance=1, glcm_angle=0, save_csv_path='feature_selection_log.csv',
                          compactness=0.1, use_background_filter=True,
                          enable_denoise=True, denoise_method='gaussian',ogd_sigma=1):
    image_list = sorted([f for f in os.listdir(cxr2_dir) if f.endswith('.png')])
    masks_list = sorted([f for f in os.listdir(masks_dir) if f.endswith('.png')])
    assert len(image_list) == len(masks_list)

    # ✅ Step 1: 统一图像预处理



    preprocessed_images = {}
    for img_name in image_list:
        img_path = os.path.join(cxr2_dir, img_name)

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        # image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)

        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        if enable_denoise:
            if denoise_method == 'gaussian':
                image = cv2.GaussianBlur(image, (5, 5), 0)
            elif denoise_method == 'median':
                image = cv2.medianBlur(image.astype(np.uint8), 5).astype(np.float32)
        preprocessed_images[img_name] = image

    # ✅ Step 2: 统一预提超像素和特征（全图左肺和右肺）
    precomputed_data = simulate_precomputed_data(
        image_list=image_list,
        preprocessed_images=preprocessed_images,
        masks_dir=masks_dir,
        n_segments=n_segments,
        compactness=compactness,
        glcm_distance=glcm_distance,
        glcm_angle=glcm_angle,
        ogd_sigma=ogd_sigma,
        cache_dir='cached_features'  # ✅ 新增缓存路径
    )

    total_features = 28
    selected = [0] * total_features
    # selected[0] = 1  # 👉 初始启用灰度均值或其它稳定特征
    print("[Init] Pre-select feature 0 to avoid null weights.")

    trial_weights = selected.copy()
    all_ious = []
    all_metrics_per_k = []  # ✅ 可选：记录每个 n_clusters 下的所有指标平均值

    for n_clusters in cluster_candidates:
        args_list = [
            (precomputed_data[img_name], trial_weights, n_clusters)
            for img_name in image_list if img_name in precomputed_data
        ]
        with Pool(cpu_count()) as pool:
            metrics_list = list(tqdm(pool.imap(process_image_from_features, args_list), total=len(args_list)))

        # 计算各指标的平均值
        mean_iou = np.mean([m['iou'] for m in metrics_list])
        mean_precision = np.mean([m['precision'] for m in metrics_list])
        mean_recall = np.mean([m['recall'] for m in metrics_list])
        mean_specificity = np.mean([m['specificity'] for m in metrics_list])

        all_ious.append(mean_iou)
        all_metrics_per_k.append({
            'n_clusters': n_clusters,
            'iou': mean_iou,
            'precision': mean_precision,
            'recall': mean_recall,
            'specificity': mean_specificity
        })

    best_miou = max(all_ious)
    best_n_clusters = cluster_candidates[np.argmax(all_ious)]

    print(f"[Init] Initial mIoU: {best_miou:.4f}, best_n_clusters: {best_n_clusters}")

    selection_history = [{
        'iteration': 0,
        'selected_feature': None,
        'miou': best_miou,
        'best_n_clusters': best_n_clusters
    }]

    for iteration in range(1, max_iter + 1):
        best_feature = -1
        best_iteration_miou = best_miou
        best_n_clusters = None

        for feature_idx in range(total_features):
            if selected[feature_idx] == 1:
                continue
            trial_weights = selected.copy()
            trial_weights[feature_idx] = 1

            all_ious = []
            all_metrics_per_k = []  # 可选：记录每个聚类数下的完整平均指标

            for n_clusters in cluster_candidates:
                args_list = [
                    (precomputed_data[img_name], trial_weights, n_clusters)
                    for img_name in image_list if img_name in precomputed_data
                ]
                with Pool(cpu_count()) as pool:
                    metrics_list = list(tqdm(pool.imap(process_image_from_features, args_list), total=len(args_list),
                                             desc=f"[Iter {iteration}] Clusters={n_clusters}, Feature={feature_idx}"))

                # 平均IoU作为评价主指标
                mean_iou = np.mean([m['iou'] for m in metrics_list])
                all_ious.append(mean_iou)

                # 可选：记录其他指标均值（如需打印或保存）
                mean_metrics = {
                    'n_clusters': n_clusters,
                    'iou': mean_iou,
                    'precision': np.mean([m['precision'] for m in metrics_list]),
                    'recall': np.mean([m['recall'] for m in metrics_list]),
                    'specificity': np.mean([m['specificity'] for m in metrics_list])
                }
                all_metrics_per_k.append(mean_metrics)

            # 选出最佳 n_clusters 对应的 IoU
            trial_miou = max(all_ious)
            trial_best_n_clusters = cluster_candidates[np.argmax(all_ious)]

            print(
                f"Iteration {iteration}, trying feature {feature_idx}, mIoU: {trial_miou:.4f}, best_n_clusters: {trial_best_n_clusters}")
            if trial_miou > best_iteration_miou:
                best_iteration_miou = trial_miou
                best_feature = feature_idx
                best_n_clusters = trial_best_n_clusters

        if best_feature == -1:
            print(f"No improvement in iteration {iteration}, stopping search.")
            break
        else:
            selected[best_feature] = 1
            best_miou = best_iteration_miou
            best_metrics = next((m for m in all_metrics_per_k if m['n_clusters'] == best_n_clusters), {})
            print(f"Selected feature {best_feature} in iteration {iteration} with mIoU {best_miou:.4f}")

            selection_history.append({
                'iteration': iteration,
                'selected_feature': best_feature,
                'miou': best_miou,
                'best_n_clusters': best_n_clusters,
                'precision': best_metrics.get('precision', 0),
                'recall': best_metrics.get('recall', 0),
                'specificity': best_metrics.get('specificity', 0)
            })
    with open(save_csv_path, 'w', newline='') as csvfile:
        fieldnames = ['iteration', 'selected_feature', 'miou', 'best_n_clusters', 'precision', 'recall', 'specificity']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for record in selection_history:
            writer.writerow(record)

    print(f"Feature selection log saved to {save_csv_path}")
    return selected, best_miou, selection_history





import numpy as np

if __name__ == '__main__':
    import os
    import csv
    import pandas as pd


    ogd_sigma =1
    use_background_filter = False
    enable_denoise = True # 👈 控制是否启用降噪
    denoise_method = 'gaussian'#'gaussian' 或 'median'

    output_dir = 'Afgreedy_resultsnhencefln50t07'
    os.makedirs(output_dir, exist_ok=True)  # 创建保存结果的文件夹

    all_results = []
    all_histories = []  # 用于保存所有distance+angle的selection history

    n_segments_list = [50]
    compactness_list = [0.1,0.3,0.5,0.7,0.9]
    distances = [2]
    angles = [0]

    for n_segments in n_segments_list:
        for compactness in compactness_list:
            print(f"\n=====> Running greedy selection for n_segments={n_segments}, compactness={compactness}")

            # ✅ 每轮清空缓存目录，强制重新生成超像素和特征
            cache_dir = 'cached_features'
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir)
                print(f"[Info] Cache directory '{cache_dir}' cleared.")

            selected_weights, best_miou, selection_history = glcm_greedy_selection(
                'splitted_cxr0/train/images', 'splitted_cxr0/train/masks',
                n_segments=n_segments,
                cluster_candidates=[2, 3, 4, 5, 6],
                max_iter=35,
                glcm_distance=2,
                glcm_angle=0,
                compactness=compactness,
                use_background_filter=use_background_filter,
                enable_denoise=enable_denoise,
                denoise_method=denoise_method,
                ogd_sigma=ogd_sigma

            )

            all_results.append({
                'n_segments': n_segments,
                'compactness': compactness,
                'selected_weights': selected_weights,
                'best_miou': best_miou,
                'distance': 1,
                'angle': 0,
                'use_background_filter': use_background_filter
            })

            for record in selection_history:
                record['n_segments'] = n_segments
                record['compactness'] = compactness
                record['distance'] = 1
                record['angle'] = 0
                record['use_background_filter'] = use_background_filter

            all_histories.extend(selection_history)

    history_csv_path = os.path.join(output_dir, "glcm_greedy_history_all.csv")
    with open(history_csv_path, 'w', newline='') as csvfile:
        fieldnames = ['iteration', 'selected_feature', 'miou', 'best_n_clusters',
                      'precision', 'recall', 'specificity',
                      'distance', 'angle', 'n_segments', 'compactness', 'use_background_filter']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for record in all_histories:
            writer.writerow(record)

    # 保存总结果
    final_csv_path = os.path.join(output_dir, "final_results_with_params.csv")
    df = pd.DataFrame(all_results)
    df.to_csv(final_csv_path, index=False)