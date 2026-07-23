"""
北疆非遗多模态检索平台 - CLIP图像特征提取模块

核心技术：
1. CLIP (Contrastive Language-Image Pre-training) 模型
2. 共享CLIP模型管理器，避免重复加载
3. 图像预处理：Resize、CenterCrop、Normalize
4. L2 归一化特征向量
"""
import os
import numpy as np
import cv2
from PIL import Image
from .clip_model import clip_manager


def read_image_cv2(image_path):
    """
    通用图片读取函数（支持 webp、png、jpg 等所有 Pillow 支持的格式）
    """
    try:
        pil_img = Image.open(image_path).convert('RGB')
        rgb_img = np.array(pil_img)
        bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        return bgr_img
    except Exception as e:
        img = cv2.imread(image_path)
        if img is not None:
            return img
        raise ValueError(f"无法读取图片: {image_path}, 错误: {e}")


class ImageFeatureExtractor:
    """
    CLIP图像特征提取器
    使用共享CLIP模型管理器提取图像特征
    """

    def __init__(self):
        self.clip_model, self.preprocess, self.tokenizer, self.device = clip_manager.get_model()
        self.model_loaded = clip_manager.is_loaded()

    def extract_color_histogram(self, image):
        """提取颜色直方图特征（备用方案）"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [30], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [20], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [14], [0, 256])
        cv2.normalize(hist_h, hist_h)
        cv2.normalize(hist_s, hist_s)
        cv2.normalize(hist_v, hist_v)
        hsv_hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])

        hist_b = cv2.calcHist([image], [0], None, [16], [0, 256])
        hist_g = cv2.calcHist([image], [1], None, [16], [0, 256])
        hist_r = cv2.calcHist([image], [2], None, [16], [0, 256])
        cv2.normalize(hist_b, hist_b)
        cv2.normalize(hist_g, hist_g)
        cv2.normalize(hist_r, hist_r)
        rgb_hist = np.concatenate([hist_b.flatten(), hist_g.flatten(), hist_r.flatten()])

        hist = np.concatenate([hsv_hist, rgb_hist])
        return hist.astype(np.float32)

    def extract_fallback_features(self, image):
        """备用：提取 OpenCV 传统特征"""
        image = cv2.resize(image, (256, 256))
        color_hist = self.extract_color_histogram(image)
        return color_hist

    def extract_clip_features(self, image_path):
        """
        使用 CLIP 提取图像特征
        返回 512 维特征向量
        """
        if not self.model_loaded:
            return None

        image = self.preprocess(Image.open(image_path)).unsqueeze(0).to(self.device)
        return clip_manager.encode_image(image)

    def extract(self, image_path):
        """
        综合特征提取入口

        Args:
            image_path: 图片文件路径

        Returns:
            L2 归一化后的特征向量
        """
        clip_features = self.extract_clip_features(image_path)
        if clip_features is not None:
            return clip_features

        image = read_image_cv2(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")

        traditional_features = self.extract_fallback_features(image)
        norm = np.linalg.norm(traditional_features)
        if norm > 0:
            traditional_features = traditional_features / norm
        return traditional_features