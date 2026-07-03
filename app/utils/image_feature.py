"""
北疆非遗多模态检索平台 - 图像特征提取模块

核心技术（课堂 CV 知识点全覆盖）：
1. OpenCV 图像预处理：缩放、色彩转换、直方图均衡化
2. 传统特征提取：颜色直方图、纹理特征（LBP）、形状轮廓、边缘方向直方图
3. 深度学习特征提取：ResNet50 预训练模型提取高层语义特征
4. 特征融合：将多维度传统特征拼接，L2 归一化
5. 分块策略：将图像分成 3x3 网格，分别提取特征后融合，提升空间信息
"""
import os
import numpy as np
import cv2
from PIL import Image


def read_image_cv2(image_path):
    """
    通用图片读取函数（支持 webp、png、jpg 等所有 Pillow 支持的格式）
    先用 Pillow 读取，再转成 OpenCV 的 BGR 格式

    Args:
        image_path: 图片文件路径

    Returns:
        numpy.ndarray: OpenCV 格式的 BGR 图像
    """
    try:
        # 先用 Pillow 读取（支持格式多）
        pil_img = Image.open(image_path).convert('RGB')
        # 转成 numpy 数组（RGB 格式）
        rgb_img = np.array(pil_img)
        # 转成 OpenCV 的 BGR 格式
        bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        return bgr_img
    except Exception as e:
        # Pillow 也读不了的话，尝试 OpenCV
        img = cv2.imread(image_path)
        if img is not None:
            return img
        raise ValueError(f"无法读取图片: {image_path}, 错误: {e}")


class ImageFeatureExtractor:
    """
    图像特征提取器
    采用 ResNet50 深度特征 + OpenCV 传统特征的融合方案
    """

    def __init__(self):
        """初始化模型"""
        self.resnet = None
        self.transform = None
        self._init_resnet()

    def _init_resnet(self):
        """
        加载预训练 ResNet50 模型（延迟加载）
        """
        try:
            import torch
            import torchvision.models as models
            from torchvision import transforms

            print("[CV模型] 加载 ResNet50 预训练模型...")
            self.resnet = models.resnet50(pretrained=True)
            # 移除最后的全连接层，只保留特征提取部分
            self.resnet = torch.nn.Sequential(*(list(self.resnet.children())[:-1]))
            self.resnet.eval()

            # 图像预处理管道
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

            # 如果有 GPU 则使用
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.resnet.to(self.device)
            print(f"[CV模型] ResNet50 加载完成（设备: {self.device}）")
            self.model_loaded = True

        except ImportError:
            print("[CV模型] 未安装 PyTorch/torchvision，将使用 OpenCV 传统特征提取")
            self.model_loaded = False
        except Exception as e:
            print(f"[CV模型] ResNet50 加载失败: {e}，将使用 OpenCV 传统特征提取")
            self.model_loaded = False

    def extract_color_histogram(self, image):
        """
        提取颜色直方图特征（HSV + RGB 双颜色空间）
        返回 128 维特征向量（HSV 64维 + RGB 64维）
        """
        # HSV 颜色空间
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [30], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [20], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [14], [0, 256])
        cv2.normalize(hist_h, hist_h)
        cv2.normalize(hist_s, hist_s)
        cv2.normalize(hist_v, hist_v)
        hsv_hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])

        # RGB 颜色空间（BGR顺序）
        hist_b = cv2.calcHist([image], [0], None, [16], [0, 256])
        hist_g = cv2.calcHist([image], [1], None, [16], [0, 256])
        hist_r = cv2.calcHist([image], [2], None, [16], [0, 256])
        cv2.normalize(hist_b, hist_b)
        cv2.normalize(hist_g, hist_g)
        cv2.normalize(hist_r, hist_r)
        rgb_hist = np.concatenate([hist_b.flatten(), hist_g.flatten(), hist_r.flatten()])

        # HSV直方图交集
        hist = np.concatenate([hsv_hist, rgb_hist])
        return hist.astype(np.float32)

    def extract_texture_feature(self, image):
        """
        提取纹理特征（LBP + 灰度共生矩阵GLCM统计量）
        LBP 描述局部纹理模式，GLCM 描述全局纹理统计特性
        返回 144 维特征向量（LBP 128维 + GLCM统计量 16维）
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # ---- LBP 特征（用快速直方图方式近似，59种均匀模式）----
        radius = 2
        n_points = 8 * radius

        # 使用 OpenCV 的 LBP 实现方式（更高效）
        # 手动实现优化版：用滑动窗口 + 向量化
        h, w = gray.shape
        lbp_hist = np.zeros(256, dtype=np.float32)

        # 优化：使用 numpy 向量化计算 LBP
        # 采样8个方向的邻居
        for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                       (1, 1), (1, 0), (1, -1), (0, -1)]:
            pass  # 用更高效的方式在下面实现

        # 快速LBP：使用比较运算的向量化实现
        center = gray[1:-1, 1:-1].astype(np.int16)
        bits = 0
        for i, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1),
                                       (1, 1), (1, 0), (1, -1), (0, -1)]):
            neighbor = gray[1+dy:h-1+dy, 1+dx:w-1+dx].astype(np.int16)
            bits += ((neighbor >= center).astype(np.uint8) << i)

        # 计算LBP直方图（降维到128维以平衡区分度和维度）
        hist, _ = np.histogram(bits.ravel(), bins=128, range=(0, 256))
        hist = hist.astype(np.float32)
        lbp_hist = cv2.normalize(hist, None, alpha=0, beta=1,
                                 norm_type=cv2.NORM_L2, dtype=cv2.CV_32F).flatten()

        # ---- GLCM 纹理统计量（灰度共生矩阵）----
        # 计算4个方向的GLCM统计量：对比度、相关性、能量、同质性
        # 使用4个距离 + 4个统计量 = 16维
        glcm_stats = []
        distances = [1, 2, 3, 5]
        angles = [0]  # 只用0度方向，避免维度过高

        for d in distances:
            # 构建水平方向的共生矩阵
            glcm = np.zeros((16, 16), dtype=np.float32)  # 降灰度到16级
            gray_quant = (gray / 16).astype(np.uint8)  # 量化到16级灰度
            h2, w2 = gray_quant.shape

            # 水平方向
            g1 = gray_quant[:, :-d].flatten()
            g2 = gray_quant[:, d:].flatten()
            for i in range(len(g1)):
                glcm[g1[i], g2[i]] += 1

            # 归一化
            glcm = glcm / (glcm.sum() + 1e-8)

            # 计算统计量
            contrast = 0  # 对比度
            correlation = 0  # 相关性
            energy = 0  # 能量
            homogeneity = 0  # 同质性
            mean_i = mean_j = 0
            std_i = std_j = 0

            for i in range(16):
                for j in range(16):
                    val = glcm[i, j]
                    contrast += val * (i - j) ** 2
                    energy += val * val
                    homogeneity += val / (1 + abs(i - j))
                    mean_i += i * val
                    mean_j += j * val

            for i in range(16):
                for j in range(16):
                    std_i += glcm[i, j] * (i - mean_i) ** 2
                    std_j += glcm[i, j] * (j - mean_j) ** 2
            std_i = np.sqrt(std_i + 1e-8)
            std_j = np.sqrt(std_j + 1e-8)

            for i in range(16):
                for j in range(16):
                    correlation += glcm[i, j] * (i - mean_i) * (j - mean_j) / (std_i * std_j + 1e-8)

            glcm_stats.extend([contrast, correlation, energy, homogeneity])

        glcm_stats = np.array(glcm_stats, dtype=np.float32)
        glcm_stats = glcm_stats / (np.linalg.norm(glcm_stats) + 1e-8)  # 归一化

        # 拼接 LBP + GLCM
        texture_features = np.concatenate([lbp_hist, glcm_stats])
        return texture_features.astype(np.float32)

    def extract_shape_feature(self, image):
        """
        提取形状特征（边缘方向直方图 + Hu矩 + 轮廓统计）
        返回 80 维特征向量（边缘方向直方图72维 + Hu矩7维 + 轮廓统计1维）
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # ---- 边缘方向直方图（HOG的简化版）----
        # 使用 Sobel 算子计算梯度幅值和方向
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(grad_x, grad_y)
        angle = cv2.phase(grad_x, grad_y, angleInDegrees=True)  # 0-360度

        # 构建 36 维方向直方图（每10度一个bin）
        edge_hist = np.zeros(36, dtype=np.float32)
        mag_flat = magnitude.flatten()
        ang_flat = angle.flatten()

        # 只考虑有一定梯度幅值的边缘点
        threshold = np.mean(mag_flat) * 0.5
        mask = mag_flat > threshold
        valid_angles = ang_flat[mask]
        valid_mags = mag_flat[mask]

        for ang, mag in zip(valid_angles, valid_mags):
            bin_idx = min(int(ang / 10), 35)
            edge_hist[bin_idx] += mag

        # 归一化
        edge_hist = edge_hist / (np.linalg.norm(edge_hist) + 1e-8)

        # ---- 分块边缘直方图（2x2 分块，每块36维）----
        h, w = gray.shape
        h2, w2 = h // 2, w // 2
        block_hists = []
        for bi in range(2):
            for bj in range(2):
                block = gray[bi*h2:(bi+1)*h2, bj*w2:(bj+1)*w2]
                gx = cv2.Sobel(block, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(block, cv2.CV_32F, 0, 1, ksize=3)
                mag = cv2.magnitude(gx, gy).flatten()
                ang = cv2.phase(gx, gy, angleInDegrees=True).flatten()
                bh = np.zeros(36, dtype=np.float32)
                th = np.mean(mag) * 0.3
                m = mag > th
                for a, m_val in zip(ang[m], mag[m]):
                    idx = min(int(a / 10), 35)
                    bh[idx] += m_val
                bh = bh / (np.linalg.norm(bh) + 1e-8)
                block_hists.append(bh)

        block_edge_hist = np.concatenate(block_hists)  # 4 * 36 = 144维

        # ---- Hu 矩形状特征 ----
        edges = cv2.Canny(gray, 100, 200)
        moments = cv2.moments(edges)
        hu_moments = cv2.HuMoments(moments)
        hu_moments = np.log1p(np.abs(hu_moments)).flatten()
        hu_moments = hu_moments / (np.linalg.norm(hu_moments) + 1e-8)

        # ---- 轮廓统计量 ----
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # 最大轮廓的周长面积比
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-8)
            contour_stat = np.array([circularity], dtype=np.float32)
        else:
            contour_stat = np.array([0.0], dtype=np.float32)

        # 拼接所有形状特征（降维：全局边缘 + Hu + 轮廓统计）
        shape_features = np.concatenate([edge_hist, hu_moments, contour_stat])
        return shape_features.astype(np.float32)

    def extract_opencv_features(self, image):
        """
        综合提取 OpenCV 传统特征（多尺度 + 多类型融合）
        颜色直方图(128) + 纹理特征(144) + 形状/边缘特征(44) = 316 维
        加上 3x3 分块颜色直方图(9*48=432) + 分块LBP(9*32=288) = 720维
        总计约 1036 维，大幅提升区分度
        """
        # 统一缩放到标准尺寸
        image = cv2.resize(image, (256, 256))

        # 全局特征
        color_hist = self.extract_color_histogram(image)      # 128维
        texture = self.extract_texture_feature(image)          # 144维
        shape = self.extract_shape_feature(image)              # 44维(36+7+1)

        # 3x3 分块特征（增加空间信息，提升区分度）
        h, w = image.shape[:2]
        block_h, block_w = h // 3, w // 3
        block_color_features = []
        block_texture_features = []

        for i in range(3):
            for j in range(3):
                block = image[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
                # 分块颜色直方图（降维到48维）
                hsv_block = cv2.cvtColor(block, cv2.COLOR_BGR2HSV)
                h_hist = cv2.calcHist([hsv_block], [0], None, [12], [0, 180]).flatten()
                s_hist = cv2.calcHist([hsv_block], [1], None, [12], [0, 256]).flatten()
                v_hist = cv2.calcHist([hsv_block], [2], None, [12], [0, 256]).flatten()
                b_hist = cv2.calcHist([block], [0], None, [12], [0, 256]).flatten()
                block_color = np.concatenate([h_hist, s_hist, v_hist, b_hist])
                block_color = block_color / (np.linalg.norm(block_color) + 1e-8)
                block_color_features.append(block_color.astype(np.float32))

                # 分块LBP纹理（降维到32维）
                gray_block = cv2.cvtColor(block, cv2.COLOR_BGR2GRAY)
                center_b = gray_block[1:-1, 1:-1].astype(np.int16)
                bits_b = 0
                for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1),
                                               (1, 1), (1, 0), (1, -1), (0, -1)]):
                    bh, bw = gray_block.shape
                    neighbor_b = gray_block[1+dy:bh-1+dy, 1+dx:bw-1+dx].astype(np.int16)
                    bits_b += ((neighbor_b >= center_b).astype(np.uint8) << k)
                lbp_hist_b, _ = np.histogram(bits_b.ravel(), bins=32, range=(0, 256))
                lbp_hist_b = lbp_hist_b.astype(np.float32)
                lbp_hist_b = lbp_hist_b / (np.linalg.norm(lbp_hist_b) + 1e-8)
                block_texture_features.append(lbp_hist_b)

        block_color_all = np.concatenate(block_color_features)  # 9 * 48 = 432维
        block_texture_all = np.concatenate(block_texture_features)  # 9 * 32 = 288维

        # 全部特征融合
        features = np.concatenate([
            color_hist,       # 128
            texture,          # 144
            shape,            # 44
            block_color_all,  # 432
            block_texture_all # 288
        ])
        return features.astype(np.float32)

    def extract_resnet_features(self, image):
        """
        使用 ResNet50 提取深度语义特征
        返回 2048 维特征向量
        """
        if not self.model_loaded:
            return None

        import torch

        # 预处理
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)

        # 提取特征（关闭梯度计算）
        with torch.no_grad():
            features = self.resnet(img_tensor)

        # 展平为 2048 维向量
        features = features.squeeze().cpu().numpy()
        return features.astype(np.float32)

    def extract(self, image_path):
        """
        综合特征提取入口

        Args:
            image_path: 图片文件路径

        Returns:
            L2 归一化后的特征向量
        """
        # 读取图片（用 Pillow 兼容 webp 等格式）
        image = read_image_cv2(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")

        # 提取 OpenCV 传统特征（约1036维，包含全局+分块特征）
        traditional_features = self.extract_opencv_features(image)

        # 提取 ResNet 深度特征（2048 维）
        deep_features = self.extract_resnet_features(image)

        if deep_features is not None:
            # 有深度特征时：深度特征为主(0.7)，传统特征为辅(0.3)
            # 先将传统特征通过零填充对齐到2048维
            trad_aligned = np.zeros(2048, dtype=np.float32)
            trad_len = min(len(traditional_features), 2048)
            trad_aligned[:trad_len] = traditional_features[:trad_len]
            # 分别归一化后加权融合
            trad_norm = trad_aligned / (np.linalg.norm(trad_aligned) + 1e-8)
            deep_norm = deep_features / (np.linalg.norm(deep_features) + 1e-8)
            combined = 0.3 * trad_norm + 0.7 * deep_norm
        else:
            # 没有深度特征时，直接使用传统特征
            # 为保持特征维度一致性，使用传统特征本身
            combined = traditional_features

        # L2 归一化
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm

        return combined
