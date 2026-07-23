"""
北疆非遗多模态检索平台 - 配置文件
"""
import os

class Config:
    """基础配置"""
    SECRET_KEY = os.environ.get('SECRET_KEY', 'beijiang-heritage-2026')

    # 数据库配置
    SQLALCHEMY_DATABASE_URI = 'sqlite:///heritage.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # 上传文件配置
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

    # 多模态检索权重（三项权重之和应为 1.0）
    IMAGE_WEIGHT = 0.4
    TEXT_WEIGHT = 0.3
    KEYWORD_WEIGHT = 0.3

    # 返回结果数量
    TOP_K = 5

    # CLIP 特征维度（ViT-B/32 模型输出 512 维特征向量）
    IMAGE_FEATURE_DIM = 512
    TEXT_FEATURE_DIM = 512

    # 示例图片目录
    SAMPLE_IMAGES_DIR = os.path.join(os.path.dirname(__file__), 'data', 'sample_images')

    # 模型缓存目录
    MODEL_CACHE_DIR = os.path.join(os.path.dirname(__file__), 'app', 'models')

    # DeepSeek API 配置
    # 在环境变量中设置：DEEPSEEK_API_KEY
    DEEPSEEK_API_KEY = os.environ.get('DEEPSEEK_API_KEY', '')
    DEEPSEEK_BASE_URL = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com/v1')
    DEEPSEEK_MODEL = os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')

    # RAG 配置
    RAG_TOP_K = 5
    RAG_MAX_TOKENS = 2048
    RAG_TEMPERATURE = 0.7