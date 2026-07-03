"""
北疆非遗多模态检索平台 - 页面路由
"""
import os
from flask import Blueprint, render_template, request, jsonify, send_from_directory, current_app
from app.database import HeritageItem
from app.utils.image_feature import ImageFeatureExtractor
from app.utils.text_feature import TextFeatureExtractor
from app.utils.multimodal_search import multimodal_search

main_bp = Blueprint('main', __name__)

# 全局特征提取器（延迟初始化）
_image_extractor = None
_text_extractor = None


def get_image_extractor():
    global _image_extractor
    if _image_extractor is None:
        _image_extractor = ImageFeatureExtractor()
    return _image_extractor


def get_text_extractor():
    global _text_extractor
    if _text_extractor is None:
        _text_extractor = TextFeatureExtractor()
    return _text_extractor


@main_bp.route('/')
def index():
    """首页 - 搜索界面"""
    return render_template('index.html')


@main_bp.route('/manage')
def manage():
    """管理页面 - 查看和管理非遗藏品库"""
    items = HeritageItem.query.all()
    return render_template('manage.html', items=items)


@main_bp.route('/detail/<int:item_id>')
def detail(item_id):
    """藏品详情页"""
    item = HeritageItem.query.get_or_404(item_id)
    return render_template('detail.html', item=item)


@main_bp.route('/about')
def about():
    """关于页面 - 项目介绍"""
    return render_template('about.html')


@main_bp.route('/images/<path:filename>')
def serve_image(filename):
    """提供藏品图片访问"""
    # 先从示例图片目录找
    sample_dir = current_app.config.get('SAMPLE_IMAGES_DIR', '')
    if sample_dir and os.path.exists(os.path.join(sample_dir, filename)):
        return send_from_directory(sample_dir, filename)
    # 再从上传目录找
    upload_dir = current_app.config['UPLOAD_FOLDER']
    if os.path.exists(os.path.join(upload_dir, filename)):
        return send_from_directory(upload_dir, filename)
    # 都没有返回 404
    return 'Image not found', 404
