"""
北疆非遗多模态检索平台 - API 路由
"""
import os
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from app.database import HeritageItem, db
from app.utils.image_feature import ImageFeatureExtractor
from app.utils.text_feature import TextFeatureExtractor
from app.utils.multimodal_search import multimodal_search
from app.utils.rag_service import rag_service

api_bp = Blueprint('api', __name__)

# 全局特征提取器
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


def allowed_file(filename):
    """检查文件类型是否合法"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in current_app.config['ALLOWED_EXTENSIONS']


# ==================== 搜索 API ====================

@api_bp.route('/search', methods=['POST'])
def search():
    """
    多模态搜索接口
    支持三种搜索模式：
    1. 纯文本搜索（text 参数）
    2. 纯图片搜索（file 参数）
    3. 图文联合搜索（同时提供 text 和 file）
    """
    text_query = request.form.get('text', '').strip()
    image_file = request.files.get('file')

    if not text_query and not image_file:
        return jsonify({'code': 400, 'message': '请至少输入文字描述或上传图片'}), 400

    image_feature = None
    text_feature = None

    # 处理图片输入
    if image_file and image_file.filename:
        if not allowed_file(image_file.filename):
            return jsonify({'code': 400, 'message': '不支持的图片格式，请上传 png/jpg/jpeg/webp/bmp'}), 400

        # 保存上传的图片
        filename = secure_filename(image_file.filename)
        save_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        image_file.save(save_path)

        # 提取图像特征
        try:
            extractor = get_image_extractor()
            image_feature = extractor.extract(save_path)
        except Exception as e:
            return jsonify({'code': 500, 'message': f'图片特征提取失败: {str(e)}'}), 500

    # 处理文本输入
    if text_query:
        try:
            extractor = get_text_extractor()
            text_feature = extractor.extract(text_query)
        except Exception as e:
            return jsonify({'code': 500, 'message': f'文本特征提取失败: {str(e)}'}), 500

    # 多模态联合检索
    try:
        top_k = current_app.config['TOP_K']
        results = multimodal_search(
            image_feature=image_feature,
            text_feature=text_feature,
            query_text=text_query,
            image_weight=current_app.config['IMAGE_WEIGHT'],
            text_weight=current_app.config['TEXT_WEIGHT'],
            keyword_weight=current_app.config.get('KEYWORD_WEIGHT', 0.3),
            top_k=top_k,
        )
    except Exception as e:
        return jsonify({'code': 500, 'message': f'检索失败: {str(e)}'}), 500

    return jsonify({
        'code': 200,
        'message': '检索成功',
        'data': results,
        'query': {
            'text': text_query,
            'has_image': image_file is not None and image_file.filename != '',
        }
    })


# ==================== 藏品管理 API ====================

@api_bp.route('/items', methods=['GET'])
def get_items():
    """获取所有藏品列表"""
    items = HeritageItem.query.all()
    data = [item.to_dict() for item in items]
    return jsonify({'code': 200, 'data': data, 'total': len(data)})


@api_bp.route('/items/<int:item_id>', methods=['GET'])
def get_item(item_id):
    """获取单个藏品详情"""
    item = HeritageItem.query.get_or_404(item_id)
    return jsonify({'code': 200, 'data': item.to_dict()})


@api_bp.route('/items', methods=['POST'])
def add_item():
    """添加新藏品"""
    name = request.form.get('name', '').strip()
    category = request.form.get('category', '').strip()
    craft = request.form.get('craft', '').strip()
    region = request.form.get('region', '').strip()
    material = request.form.get('material', '').strip()
    description = request.form.get('description', '').strip()
    inheritor = request.form.get('inheritor', '').strip()
    image_file = request.files.get('file')

    if not name or not category:
        return jsonify({'code': 400, 'message': '藏品名称和类别为必填项'}), 400

    image_filename = None
    if image_file and image_file.filename:
        if not allowed_file(image_file.filename):
            return jsonify({'code': 400, 'message': '不支持的图片格式'}), 400
        image_filename = secure_filename(image_file.filename)
        save_path = os.path.join(current_app.config['UPLOAD_FOLDER'], image_filename)
        image_file.save(save_path)

    # 创建新藏品
    item = HeritageItem(
        name=name, category=category, craft=craft,
        region=region, material=material,
        description=description, inheritor=inheritor,
        image_filename=image_filename,
    )

    # 计算文本特征
    text_content = f"{name} {category} {craft} {region} {material} {description}"
    text_extractor = get_text_extractor()
    text_vec = text_extractor.extract(text_content)
    item.set_text_feature(text_vec)

    # 计算图像特征
    if image_filename:
        try:
            image_extractor = get_image_extractor()
            img_path = os.path.join(current_app.config['UPLOAD_FOLDER'], image_filename)
            img_vec = image_extractor.extract(img_path)
            item.set_image_feature(img_vec)
        except Exception as e:
            print(f"[警告] 图像特征提取失败: {e}")

    db.session.add(item)
    db.session.commit()

    return jsonify({'code': 200, 'message': '添加成功', 'data': item.to_dict()})


@api_bp.route('/items/<int:item_id>', methods=['DELETE'])
def delete_item(item_id):
    """删除藏品"""
    item = HeritageItem.query.get_or_404(item_id)
    db.session.delete(item)
    db.session.commit()
    return jsonify({'code': 200, 'message': '删除成功'})


@api_bp.route('/items/<int:item_id>', methods=['PUT'])
def update_item(item_id):
    """更新藏品信息"""
    item = HeritageItem.query.get_or_404(item_id)
    data = request.get_json()

    for field in ['name', 'category', 'craft', 'region', 'material', 'description', 'inheritor']:
        if field in data:
            setattr(item, field, data[field])

    # 重新计算文本特征
    text_content = f"{item.name} {item.category} {item.craft} {item.region} {item.material} {item.description}"
    text_extractor = get_text_extractor()
    text_vec = text_extractor.extract(text_content)
    item.set_text_feature(text_vec)

    db.session.commit()
    return jsonify({'code': 200, 'message': '更新成功', 'data': item.to_dict()})


# ==================== RAG 对话 API ====================

@api_bp.route('/chat', methods=['POST'])
def chat():
    """
    RAG对话接口 - 基于多模态检索的智能问答

    支持：
    1. 纯文本提问
    2. 图片+文本提问
    3. 历史对话上下文
    """
    text_query = request.form.get('text', '').strip()
    image_file = request.files.get('file')
    history = request.form.get('history', '')

    if not text_query and not image_file:
        return jsonify({'code': 400, 'message': '请输入问题或上传图片'}), 400

    # 处理历史对话（可选）
    try:
        history_data = json.loads(history) if history else []
    except:
        history_data = []

    # 处理图片输入
    image_path = None
    if image_file and image_file.filename:
        if not allowed_file(image_file.filename):
            return jsonify({'code': 400, 'message': '不支持的图片格式'}), 400

        filename = secure_filename(image_file.filename)
        image_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        image_file.save(image_path)

    # RAG查询
    try:
        top_k = current_app.config.get('RAG_TOP_K', 5)
        result = rag_service.query(text_query, image_path, top_k)

        return jsonify({
            'code': 200,
            'message': '查询成功',
            'data': {
                'answer': result['answer'],
                'sources': result['sources'],
                'success': result['success'],
            }
        })

    except Exception as e:
        return jsonify({'code': 500, 'message': f'对话失败: {str(e)}'}), 500


@api_bp.route('/chat/stream', methods=['POST'])
def chat_stream():
    """
    RAG对话接口 - 流式返回（简化版）
    """
    text_query = request.form.get('text', '').strip()

    if not text_query:
        return jsonify({'code': 400, 'message': '请输入问题'}), 400

    try:
        top_k = current_app.config.get('RAG_TOP_K', 5)
        result = rag_service.query(text_query, None, top_k)

        return jsonify({
            'code': 200,
            'message': '查询成功',
            'data': {
                'answer': result['answer'],
                'sources': result['sources'],
            }
        })

    except Exception as e:
        return jsonify({'code': 500, 'message': f'对话失败: {str(e)}'}), 500
