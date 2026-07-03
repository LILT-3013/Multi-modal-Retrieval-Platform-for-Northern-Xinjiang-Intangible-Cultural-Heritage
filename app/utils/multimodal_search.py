"""
北疆非遗多模态检索平台 - 多模态融合检索模块

核心算法（课堂核心知识点 + 优化增强）：
1. 关键词精确匹配：名称、类别、工艺、地区、材质等字段命中加分
2. TF-IDF 语义相似度：基于余弦相似度的文本向量匹配
3. 图像相似度：基于余弦相似度的图像特征匹配
4. 多模态融合：加权求和，综合打分
5. Top-K 排序返回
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
    计算关键词匹配得分（核心优化！）
    
    策略：
    - 名称完全包含关键词：最高权重
    - 类别/工艺/地区/材质命中：较高权重
    - 描述中命中关键词：基础权重
    - 多关键词命中叠加
    - 完整词匹配比分词匹配权重更高
    
    Returns:
        float: 关键词匹配得分 [0, 1]
    """
    if not query_text or not query_text.strip():
        return 0.0
    
    query = query_text.strip().lower()
    
    # 用 jieba 分词获取查询关键词
    query_words = [w.strip().lower() for w in jieba.lcut(query) if len(w.strip()) >= 1]
    # 同时保留原查询作为整体关键词（权重更高）
    query_words.append(query)
    # 去重
    query_words = list(set(query_words))
    
    if not query_words:
        return 0.0
    
    # 各字段权重（名称权重最高，因为用户搜名称时应该直接命中）
    field_weights = {
        'name': 50.0,        # 名称权重最高
        'category': 28.0,    # 类别
        'craft': 25.0,       # 工艺
        'region': 25.0,      # 地区
        'material': 22.0,    # 材质
        'description': 12.0, # 描述
        'inheritor': 6.0,    # 传承人
    }

    total_score = 0.0
    max_possible = sum(field_weights.values())  # 理论最高分

    item_texts = {
        'name': item.name or '',
        'category': item.category or '',
        'craft': item.craft or '',
        'region': item.region or '',
        'material': item.material or '',
        'description': item.description or '',
        'inheritor': item.inheritor or '',
    }

    # 先统计所有命中的词，用于描述字段的多词命中加分
    all_hit_words = set()

    for field, text in item_texts.items():
        text_lower = text.lower()
        weight = field_weights.get(field, 5.0)

        # 统计命中的关键词
        hit_words = []
        for word in query_words:
            if not word:
                continue
            if word in text_lower:
                hit_words.append(word)
                all_hit_words.add(word)

        if hit_words:
            # 找到最长的命中词，用它来计算得分（避免分词碎片干扰）
            longest_hit = max(hit_words, key=len)
            # 命中词越长，得分越高（完整名称命中应该得满分）
            hit_ratio = min(len(longest_hit) / max(len(text_lower), 1), 1.0)
            # 基础分：只要命中就给 70% 的字段权重
            base_score = weight * 0.7
            # 额外分：根据命中词长度比例给分
            bonus_score = weight * 0.3 * hit_ratio
            field_score = base_score + bonus_score
            total_score += field_score

    # 额外加分：描述中命中多个不同关键词（说明语义更相关）
    desc_text = item_texts['description'].lower()
    desc_hits = sum(1 for w in all_hit_words if w and w in desc_text)
    if desc_hits >= 3:
        total_score += field_weights['description'] * 0.5
    elif desc_hits >= 2:
        total_score += field_weights['description'] * 0.25

    # 超级加分：名称中直接命中查询词（用户最可能想找的就是这个）
    name_text = item_texts['name'].lower()
    query_lower = query.lower()
    if query_lower in name_text and len(query_lower) >= 2:
        # 名称直接命中，加一个大幅 bonus，确保名称命中的排最前面
        total_score += max_possible * 0.3
    
    # 归一化到 [0, 1] 区间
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
    多模态融合检索（增强版）

    流程：
    1. 遍历数据库中所有藏品
    2. 计算关键词匹配得分（精确匹配，高权重）
    3. 计算 TF-IDF 文本相似度（语义匹配）
    4. 计算图像相似度
    5. 加权融合得到综合评分
    6. 按评分降序排序，返回 Top-K 结果

    Args:
        image_feature: 查询图像特征向量（numpy array，可为 None）
        text_feature: 查询文本特征向量（numpy array，可为 None）
        query_text: 查询文本原文（用于关键词匹配）
        image_weight: 图像特征权重（默认 0.4）
        text_weight: 文本 TF-IDF 权重（默认 0.3）
        keyword_weight: 关键词匹配权重（默认 0.3）
        top_k: 返回前 K 个结果

    Returns:
        list: 检索结果列表，每个元素为字典
    """
    if image_feature is None and text_feature is None and not query_text:
        raise ValueError("至少需要提供图像特征或文本特征之一")

    # 动态调整权重
    has_image = image_feature is not None
    has_text = text_feature is not None and query_text and query_text.strip()
    
    if has_image and not has_text:
        # 只有图片：全靠图像特征
        image_weight, text_weight, keyword_weight = 1.0, 0.0, 0.0
    elif has_text and not has_image:
        # 只有文字：关键词匹配为主（70%），TF-IDF 语义为辅（30%）
        image_weight = 0.0
        keyword_weight = 0.7
        text_weight = 0.3
    # 如果两者都有，保持传入的权重比例

    # 从数据库获取所有藏品
    items = HeritageItem.query.all()

    results = []
    for item in items:
        # 1. 计算图像相似度
        img_sim = 0.0
        if has_image:
            db_img_feature = item.get_image_feature()
            if db_img_feature is not None:
                img_sim = cosine_similarity(image_feature, db_img_feature)
                # 特征已经L2归一化，余弦相似度范围约[0,1]
                # 做截断确保在合理范围内
                img_sim = max(0.0, min(1.0, img_sim))

        # 2. 计算 TF-IDF 文本相似度
        txt_sim = 0.0
        if has_text:
            db_txt_feature = item.get_text_feature()
            if db_txt_feature is not None:
                # 维度对齐
                query_vec = text_feature
                db_vec = db_txt_feature
                max_dim = max(len(query_vec), len(db_vec))
                query_padded = np.zeros(max_dim, dtype=np.float32)
                db_padded = np.zeros(max_dim, dtype=np.float32)
                query_padded[:len(query_vec)] = query_vec
                db_padded[:len(db_vec)] = db_vec
                txt_sim = cosine_similarity(query_padded, db_padded)
                # 映射到 [0,1]
                txt_sim = max(0.0, min(1.0, (txt_sim + 1) / 2))

        # 3. 计算关键词匹配得分（核心！直接命中的得分很高）
        keyword_sim = 0.0
        if query_text and query_text.strip():
            keyword_sim = calculate_keyword_score(query_text, item)

        # 4. 加权融合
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

    # 按综合评分降序排序
    results.sort(key=lambda x: x['score'], reverse=True)

    # 返回 Top-K
    return results[:top_k]
