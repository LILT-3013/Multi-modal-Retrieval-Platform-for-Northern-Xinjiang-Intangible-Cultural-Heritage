"""
北疆非遗多模态检索平台 - 多模态融合检索模块

核心算法（课堂核心知识点）：
1. 图像相似度计算：基于余弦相似度
2. 文本相似度计算：基于余弦相似度
3. 多模态融合：加权求和，综合打分
4. Top-K 排序返回
"""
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


def multimodal_search(
    image_feature=None,
    text_feature=None,
    image_weight=0.6,
    text_weight=0.4,
    top_k=5,
):
    """
    多模态融合检索

    流程：
    1. 遍历数据库中所有藏品
    2. 分别计算图像相似度和文本相似度
    3. 加权融合得到综合评分
    4. 按评分降序排序，返回 Top-K 结果

    Args:
        image_feature: 查询图像特征向量（numpy array，可为 None）
        text_feature: 查询文本特征向量（numpy array，可为 None）
        image_weight: 图像特征权重（默认 0.6）
        text_weight: 文本特征权重（默认 0.4）
        top_k: 返回前 K 个结果

    Returns:
        list: 检索结果列表，每个元素为字典
    """
    if image_feature is None and text_feature is None:
        raise ValueError("至少需要提供图像特征或文本特征之一")

    # 动态调整权重：如果只有一种模态，权重归一化
    has_image = image_feature is not None
    has_text = text_feature is not None

    if has_image and not has_text:
        image_weight, text_weight = 1.0, 0.0
    elif has_text and not has_image:
        image_weight, text_weight = 0.0, 1.0

    # 从数据库获取所有藏品
    items = HeritageItem.query.all()
 
    # 图像特征调试输出
    print("图像特征张量维度：", img_feat.shape)
    print("图像特征均值：", torch.mean(img_feat).item())

    # 文本特征调试输出
    print("文本特征张量维度：", text_feat.shape)

    # 图文匹配相似度
    sim_matrix = torch.matmul(img_feat, text_feat.T)
    print("图文相似度矩阵：\n", sim_matrix)

    results = []
    for item in items:
        # 计算图像相似度
        img_sim = 0.0
        if has_image:
            db_img_feature = item.get_image_feature()
            if db_img_feature is not None:
                img_sim = cosine_similarity(image_feature, db_img_feature)

        # 计算文本相似度
        txt_sim = 0.0
        if has_text:
            db_txt_feature = item.get_text_feature()
            if db_txt_feature is not None:
                # 如果维度不同，使用零填充匹配
                query_vec = text_feature
                db_vec = db_txt_feature
                max_dim = max(len(query_vec), len(db_vec))
                query_padded = np.zeros(max_dim, dtype=np.float32)
                db_padded = np.zeros(max_dim, dtype=np.float32)
                query_padded[:len(query_vec)] = query_vec
                db_padded[:len(db_vec)] = db_vec
                txt_sim = cosine_similarity(query_padded, db_padded)

        # 加权融合
        combined_score = image_weight * img_sim + text_weight * txt_sim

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
        })

    # 按综合评分降序排序
    results.sort(key=lambda x: x['score'], reverse=True)

    # 返回 Top-K
    return results[:top_k]
