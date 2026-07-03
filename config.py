"""
北疆非遗多模态检索平台 - 配置文件
"""
import os

class Config:
    """基础配置"""
    # Flask 密钥
    SECRET_KEY = os.environ.get('SECRET_KEY', 'beijiang-heritage-2026')

    # 数据库配置
    SQLALCHEMY_DATABASE_URI = 'sqlite:///heritage.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # 上传文件配置
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 最大 16MB
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

    # 多模态检索权重（三项权重之和应为 1.0）
    IMAGE_WEIGHT = 0.4     # 图像特征权重
    TEXT_WEIGHT = 0.3      # 文本 TF-IDF 语义权重
    KEYWORD_WEIGHT = 0.3   # 关键词精确匹配权重

    # 返回结果数量
    TOP_K = 5

    # 图像特征维度 (ResNet50 最后全连接层前一层的输出维度)
    IMAGE_FEATURE_DIM = 2048

    # 文本特征维度 (TF-IDF 向量维度，由词表大小决定)
    TEXT_FEATURE_DIM = 500

    # 示例图片目录
    SAMPLE_IMAGES_DIR = os.path.join(os.path.dirname(__file__), 'data', 'sample_images')

    # 模型缓存目录
    MODEL_CACHE_DIR = os.path.join(os.path.dirname(__file__), 'app', 'models')
