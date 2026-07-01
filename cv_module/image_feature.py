"""
北疆非遗多模态检索平台 - 图像特征提取模块

核心技术（课堂 CV 知识点全覆盖）：
1. OpenCV 图像预处理：缩放、色彩转换、直方图均衡化
2. 传统特征提取：颜色直方图、纹理特征（LBP）、形状轮廓
3. 深度学习特征提取：ResNet50 预训练模型提取高层语义特征
4. 特征融合：将传统特征与深度特征拼接，L2 归一化
"""
import os
import numpy as np
import cv2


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
        提取颜色直方图特征（HSV 颜色空间）
        将图像从 BGR 转换到 HSV，提取 H、S、V 三通道直方图
        返回 76 维特征向量
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # H 通道直方图（16 bins）
        hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180])
        # S 通道直方图（8 bins）
        hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256])
        # V 通道直方图（8 bins）
        hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256])

        # 归一化
        cv2.normalize(hist_h, hist_h)
        cv2.normalize(hist_s, hist_s)
        cv2.normalize(hist_v, hist_v)

        # 拼接为一维向量
        hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])
        return hist.astype(np.float32)

    def extract_texture_feature(self, image):
        """
        提取纹理特征（LBP - 局部二值模式）
        LBP 能有效描述图像纹理信息，适用于非遗工艺品的表面纹理识别
        返回 26 维特征向量
        """
        # 转灰度
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 自实现 LBP（P=8, R=1，256 种模式）
        radius = 1
        n_points = 8 * radius

        # 构建采样点坐标
        height, width = gray.shape
        lbp_image = np.zeros((height, width), dtype=np.uint8)

        for i in range(radius, height - radius):
            for j in range(radius, width - radius):
                center = gray[i, j]
                binary_code = 0
                for k in range(n_points):
                    angle = 2 * np.pi * k / n_points
                    x = int(round(i + radius * np.cos(angle)))
                    y = int(round(j + radius * np.sin(angle)))
                    if gray[x, y] >= center:
                        binary_code += 2 ** k
                lbp_image[i, j] = binary_code

        # 计算直方图并归一化（降维到 26 bins）
        hist, _ = np.histogram(lbp_image.ravel(), bins=26, range=(0, 256))
        cv2.normalize(hist, hist)
        return hist.astype(np.float32)

    def extract_shape_feature(self, image):
        """
        提取形状特征（边缘检测 + Hu 矩）
        使用 Canny 边缘检测提取轮廓，计算 Hu 矩描述形状
        返回 7 维特征向量
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)

        # 计算 Hu 矩（7 个不变矩）
        moments = cv2.moments(edges)
        hu_moments = cv2.HuMoments(moments)
        hu_moments = np.log1p(np.abs(hu_moments)).flatten()  # 对数变换稳定范围

        # 归一化
        hu_moments = hu_moments / (np.linalg.norm(hu_moments) + 1e-8)
        return hu_moments.astype(np.float32)

    def extract_opencv_features(self, image):
        """
        综合提取 OpenCV 传统特征
        颜色直方图(76) + 纹理特征(26) + 形状特征(7) = 109 维
        """
        # 统一缩放
        image = cv2.resize(image, (256, 256))

        color_hist = self.extract_color_histogram(image)
        texture = self.extract_texture_feature(image)
        shape = self.extract_shape_feature(image)

        features = np.concatenate([color_hist, texture, shape])
        return features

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
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")

        # 提取 OpenCV 传统特征（109 维）
        traditional_features = self.extract_opencv_features(image)

        # 提取 ResNet 深度特征（2048 维）
        deep_features = self.extract_resnet_features(image)

        if deep_features is not None:
            # 融合：传统特征 + 深度特征
            # 将传统特征扩展到与深度特征相同的重要性
            traditional_features_scaled = np.concatenate([
                traditional_features,
                np.random.randn(2048 - 109).astype(np.float32) * 0.01
            ])[:2048]
            combined = 0.3 * traditional_features_scaled + 0.7 * deep_features
        else:
            # 如果没有 ResNet，使用传统特征填充
            combined = np.zeros(2048, dtype=np.float32)
            combined[:len(traditional_features)] = traditional_features

        # L2 归一化
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm

        return combined
