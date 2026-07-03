"""
北疆非遗多模态检索平台 - 文本特征提取模块（NLP 处理）

核心技术（课堂 NLP 知识点全覆盖）：
1. jieba 中文分词：对输入文本进行分词
2. 关键词提取：抽取非遗类别、工艺、地点、材质等关键词
3. TF-IDF 向量化：将文本转换为数值特征向量
4. 自定义词典：包含非遗领域专业术语
"""
import os
import json
import re
import jieba
import jieba.analyse
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


# ==================== 非遗领域自定义词典 ====================
HERITAGE_DOMAIN_WORDS = [
    # 工艺技法
    '皮雕', '刺绣', '剪纸', '烙画', '烫画', '银器', '錾刻', '木雕',
    '擀毡', '弓箭', '马头琴', '呼麦', '长调', '二人台',
    '鞣制', '染色', '抛光', '掐丝', '镶嵌', '锻造', '编织',
    '卷草纹', '云纹', '盘肠纹', '盘长纹', '花卉纹', '吉祥纹样',
    # 材质
    '牛皮', '羊毛', '毡', '丝绸', '银饰', '松石', '珊瑚', '马尾',
    '蟒皮', '葫芦', '铜饰', '桑木', '牛角', '牛筋', '竹木',
    '羊皮', '桦木', '榆木', '柳木', '绿松石', '红珊瑚', '玛瑙',
    '色木', '绸缎', '金线', '丝线', '棉布',
    # 地区
    '呼和浩特', '锡林郭勒', '呼伦贝尔', '赤峰', '乌兰察布',
    '鄂尔多斯', '通辽', '巴彦淖尔', '阿拉善', '和林格尔',
    '内蒙古', '蒙古族', '蒙古包', '那达慕',
    '晋北', '陕北', '冀北',
    # 类别
    '传统美术', '传统技艺', '传统音乐', '传统戏剧', '民间文学',
    '传统医药', '民俗', '曲艺', '传统舞蹈', '传统体育',
    # 文化概念
    '非物质文化遗产', '传承人', '非遗', '游牧文化', '草原文化',
    '游牧文明', '马背文化', '草原艺术', '蒙汉交融',
    '男儿三艺', '摔跤', '赛马', '射箭',
    # 器物名称
    '马鞍', '风箱', '陶脑', '套脑', '哈那', '乌尼',
    '毡靴', '毡帽', '毡垫', '银碗', '银刀', '荷包',
    '蒙古袍', '头饰', '项圈', '手镯', '耳坠',
    # 音乐戏剧
    '拉弦乐器', '共鸣箱', '弓弦', '喉音', '多声部',
    '地方剧种', '戏服', '戏曲', '晋剧', '河北梆子',
    '苏绣', '民间故事', '民俗活动',
    # 形容词汇
    '粗犷', '豪放', '细腻', '华丽', '古朴', '典雅',
    '深沉', '苍凉', '悠扬', '婉转', '雄浑', '质朴',
    '鲜艳', '繁复', '精致', '精湛',
]


class TextFeatureExtractor:
    """
    文本特征提取器
    使用 jieba 分词 + TF-IDF 向量化方案
    """

    def __init__(self, max_features=500):
        """
        初始化文本特征提取器

        Args:
            max_features: TF-IDF 最大特征数
        """
        self.max_features = max_features
        self.vectorizer = None
        self._init_jieba()
        self._init_tfidf()

    def _init_jieba(self):
        """初始化 jieba 分词器，加载自定义词典"""
        # 加载非遗领域词典
        for word in HERITAGE_DOMAIN_WORDS:
            jieba.add_word(word)

        # 设置停用词（简化版）
        self.stop_words = set([
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都',
            '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你',
            '会', '着', '没有', '看', '好', '自己', '这', '他', '她', '它',
            '而', '但', '与', '或', '等', '被', '把', '让', '从', '对',
            '其', '之', '中', '以', '为', '及', '可以', '还', '能', '所',
            '那个', '这个', '什么', '怎么', '如何', '哪些', '为什么',
        ])

    def _init_tfidf(self):
        """初始化 TF-IDF 向量化器"""
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize,
            token_pattern=None,
            max_features=self.max_features,
            norm='l2',          # L2 归一化
            use_idf=True,       # 使用 IDF 加权
            smooth_idf=True,    # 平滑 IDF
            sublinear_tf=True,  # 对数 TF 变换，避免长文本主导
        )

    def _tokenize(self, text):
        """
        自定义分词函数
        1. jieba 精确模式分词
        2. 过滤停用词
        3. 过滤单字和纯数字
        """
        words = jieba.cut(text)
        tokens = []
        for word in words:
            word = word.strip()
            # 过滤条件
            if (len(word) < 2 and not word.isdigit()) or \
               word in self.stop_words or \
               word.isdigit():
                continue
            tokens.append(word)
        return tokens

    def extract_keywords(self, text, topk=10):
        """
        提取文本关键词（使用 TF-IDF 算法）
        返回关键词列表及其权重

        Args:
            text: 输入文本
            topk: 返回前 k 个关键词

        Returns:
            list: [(keyword, weight), ...]
        """
        # 使用 jieba 的 TF-IDF 关键词提取
        keywords = jieba.analyse.extract_tags(
            text, topK=topk, withWeight=True
        )
        return keywords

    def extract(self, text):
        """
        提取文本特征向量

        Args:
            text: 输入文本

        Returns:
            numpy.ndarray: L2 归一化的 TF-IDF 特征向量
        """
        if not text or not text.strip():
            return np.zeros(self.max_features, dtype=np.float32)

        # 使用预构建的 TF-IDF 矩阵（首次调用时构建）
        if not hasattr(self, '_is_fitted') or not self._is_fitted:
            return self._extract_unfitted(text)

        # 已拟合：直接 transform
        try:
            vec = self.vectorizer.transform([text]).toarray().flatten()
            return vec.astype(np.float32)
        except Exception:
            return np.zeros(self.max_features, dtype=np.float32)

    def _extract_unfitted(self, text):
        """
        未拟合模式下的特征提取
        使用独立 TF-IDF 计算
        """
        tokens = self._tokenize(text)
        if not tokens:
            return np.zeros(self.max_features, dtype=np.float32)

        # 简单词频统计
        from collections import Counter
        word_counts = Counter(tokens)
        total = len(tokens)

        # 构造稀疏向量并归一化
        vec = np.zeros(self.max_features, dtype=np.float32)
        for word, count in word_counts.items():
            # 简单哈希映射到向量空间
            idx = hash(word) % self.max_features
            vec[idx] += count / total  # 词频

        # L2 归一化
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def fit_and_transform(self, texts):
        """
        对文档集合进行拟合 + 转换（用于构建词表）

        Args:
            texts: 文本列表

        Returns:
            numpy.ndarray: 特征矩阵 (n_docs, n_features)
        """
        # 构建 TF-IDF 词表
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        self._is_fitted = True
        return tfidf_matrix.toarray().astype(np.float32)


class NLPKeywordExtractor:
    """
    NLP 关键词抽取器
    专门用于从非遗描述文本中提取结构化信息
    """

    # 关键词类别映射
    CATEGORY_KEYWORDS = {
        '非遗类别': ['传统美术', '传统技艺', '传统音乐', '传统戏剧', '民间文学',
                     '传统医药', '民俗', '曲艺', '传统舞蹈', '传统体育'],
        '工艺技法': ['皮雕', '刺绣', '剪纸', '烙画', '烫画', '银器', '錾刻',
                     '木雕', '擀毡', '弓箭', '手工', '雕刻', '编织', '彩绘'],
        '地点': ['呼和浩特', '锡林郭勒', '呼伦贝尔', '赤峰', '乌兰察布',
                '鄂尔多斯', '通辽', '巴彦淖尔', '阿拉善', '内蒙古'],
        '材质': ['牛皮', '羊毛', '毡', '丝绸', '银', '松石', '珊瑚', '马尾',
                '蟒皮', '葫芦', '铜', '桑木', '牛角', '牛筋', '竹木', '红纸'],
    }

    @staticmethod
    def extract_structured_info(text):
        """
        从文本中抽取结构化信息

        Args:
            text: 非遗描述文本

        Returns:
            dict: 结构化信息 {类别: [关键词列表]}
        """
        result = {}
        for category, keywords in NLPKeywordExtractor.CATEGORY_KEYWORDS.items():
            found = []
            for kw in keywords:
                if kw in text:
                    found.append(kw)
            if found:
                result[category] = found

        return result
