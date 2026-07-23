"""
北疆非遗多模态检索平台 - CLIP跨模态检索模块

核心算法：
1. CLIP 跨模态特征匹配：图像和文本在同一向量空间中直接计算余弦相似度
2. 关键词精确匹配：名称、类别、工艺、地区、材质等字段命中加分
3. 多模态融合：加权求和，综合打分
4. Top-K 排序返回
"""
import jieba
import numpy as np
from app.database import HeritageItem, db


def cosine_similarity(vec_a, vec_b):
    """
    计算两个向量的余弦相似度

    公式: sim(A, B) = (A · B) / (||A|| * ||B||)

    Args:
        vec_a: 向量 A
        vec_b: 向量 B

    Returns:
        float: 余弦相似度，范围 [-1, 1]
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def calculate_keyword_score(query_text, item):
    """
    计算关键词匹配得分

    策略：
    - 名称完全包含关键词：最高权重
    - 类别/工艺/地区/材质命中：较高权重
    - 描述中命中关键词：基础权重
    - 多关键词命中叠加

    Returns:
        float: 关键词匹配得分 [0, 1]
    """
    if not query_text or not query_text.strip():
        return 0.0

    query = query_text.strip().lower()

    query_words = [w.strip().lower() for w in jieba.lcut(query) if len(w.strip()) >= 1]
    query_words.append(query)
    query_words = list(set(query_words))

    if not query_words:
        return 0.0

    field_weights = {
        'name': 50.0,
        'category': 28.0,
        'craft': 25.0,
        'region': 25.0,
        'material': 22.0,
        'description': 12.0,
        'inheritor': 6.0,
    }

    total_score = 0.0
    max_possible = sum(field_weights.values())

    item_texts = {
        'name': item.name or '',
        'category': item.category or '',
        'craft': item.craft or '',
        'region': item.region or '',
        'material': item.material or '',
        'description': item.description or '',
        'inheritor': item.inheritor or '',
    }

    all_hit_words = set()

    for field, text in item_texts.items():
        text_lower = text.lower()
        weight = field_weights.get(field, 5.0)

        hit_words = []
        for word in query_words:
            if not word:
                continue
            if word in text_lower:
                hit_words.append(word)
                all_hit_words.add(word)

        if hit_words:
            longest_hit = max(hit_words, key=len)
            hit_ratio = min(len(longest_hit) / max(len(text_lower), 1), 1.0)
            base_score = weight * 0.7
            bonus_score = weight * 0.3 * hit_ratio
            field_score = base_score + bonus_score
            total_score += field_score

    desc_text = item_texts['description'].lower()
    desc_hits = sum(1 for w in all_hit_words if w and w in desc_text)
    if desc_hits >= 3:
        total_score += field_weights['description'] * 0.5
    elif desc_hits >= 2:
        total_score += field_weights['description'] * 0.25

    name_text = item_texts['name'].lower()
    query_lower = query.lower()
    if query_lower in name_text and len(query_lower) >= 2:
        total_score += max_possible * 0.3

    normalized_score = min(total_score / max_possible, 1.0)
    return normalized_score


def multimodal_search(
    image_feature=None,
    text_feature=None,
    query_text=None,
    image_weight=0.4,
    text_weight=0.3,
    keyword_weight=0.3,
    top_k=5,
):
    """
    CLIP跨模态融合检索

    流程：
    1. 遍历数据库中所有藏品
    2. 计算CLIP跨模态相似度（图像-图像、文本-文本、图像-文本）
    3. 计算关键词匹配得分
    4. 加权融合得到综合评分
    5. 按评分降序排序，返回 Top-K 结果

    CLIP特性：图像和文本特征在同一512维向量空间中，可直接计算余弦相似度

    Args:
        image_feature: 查询图像特征向量（numpy array，可为 None）
        text_feature: 查询文本特征向量（numpy array，可为 None）
        query_text: 查询文本原文（用于关键词匹配）
        image_weight: 图像特征权重（默认 0.4）
        text_weight: 文本特征权重（默认 0.3）
        keyword_weight: 关键词匹配权重（默认 0.3）
        top_k: 返回前 K 个结果

    Returns:
        list: 检索结果列表，每个元素为字典
    """
    if image_feature is None and text_feature is None and not query_text:
        raise ValueError("至少需要提供图像特征或文本特征之一")

    has_image = image_feature is not None
    has_text = text_feature is not None and query_text and query_text.strip()

    if has_image and not has_text:
        image_weight, text_weight, keyword_weight = 1.0, 0.0, 0.0
    elif has_text and not has_image:
        image_weight = 0.0
        keyword_weight = 0.7
        text_weight = 0.3

    items = HeritageItem.query.all()

    results = []
    for item in items:
        img_sim = 0.0
        txt_sim = 0.0

        db_img_feature = item.get_image_feature()
        db_txt_feature = item.get_text_feature()

        if has_image:
            if db_img_feature is not None:
                img_sim = cosine_similarity(image_feature, db_img_feature)
            elif db_txt_feature is not None:
                img_sim = cosine_similarity(image_feature, db_txt_feature)
            img_sim = max(0.0, min(1.0, img_sim))

        if has_text:
            if db_txt_feature is not None:
                txt_sim = cosine_similarity(text_feature, db_txt_feature)
            elif db_img_feature is not None:
                txt_sim = cosine_similarity(text_feature, db_img_feature)
            txt_sim = max(0.0, min(1.0, (txt_sim + 1) / 2))

        keyword_sim = 0.0
        if query_text and query_text.strip():
            keyword_sim = calculate_keyword_score(query_text, item)

        combined_score = (
            image_weight * img_sim
            + text_weight * txt_sim
            + keyword_weight * keyword_sim
        )

        results.append({
            'id': item.id,
            'name': item.name,
            'category': item.category,
            'craft': item.craft,
            'region': item.region,
            'material': item.material,
            'description': item.description,
            'inheritor': item.inheritor,
            'image_filename': item.image_filename,
            'score': round(combined_score, 4),
            'image_similarity': round(img_sim, 4),
            'text_similarity': round(txt_sim, 4),
            'keyword_similarity': round(keyword_sim, 4),
        })

    results.sort(key=lambda x: x['score'], reverse=True)

    return results[:top_k]