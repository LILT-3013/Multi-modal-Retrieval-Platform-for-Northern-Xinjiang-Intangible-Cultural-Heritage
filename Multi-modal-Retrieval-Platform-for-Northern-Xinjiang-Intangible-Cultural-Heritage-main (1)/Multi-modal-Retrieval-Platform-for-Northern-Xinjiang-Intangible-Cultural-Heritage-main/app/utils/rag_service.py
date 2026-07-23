"""
北疆非遗多模态检索平台 - RAG服务模块

RAG (Retrieval-Augmented Generation) 流程：
1. 用户提问 → 多模态检索 → 获取相关非遗资料
2. 将检索结果作为上下文 → 调用LLM生成回答
3. 返回包含资料引用的自然语言回答
"""

import json
import logging
from app.database import HeritageItem
from app.utils.multimodal_search import multimodal_search
from app.utils.image_feature import ImageFeatureExtractor
from app.utils.text_feature import TextFeatureExtractor
from app.utils.deepseek_client import deepseek_client

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一位北疆非物质文化遗产专家助手。
你的任务是基于提供的非遗资料，用自然、友好的语言回答用户的问题。

规则：
1. 必须基于提供的资料回答，不要编造信息
2. 如果资料中没有相关信息，要明确说明"未找到相关资料"
3. 回答要引用资料中的具体项目名称和信息
4. 保持回答简洁明了，突出重点
5. 使用中文回答

资料格式：
- 每个资料项包含：名称、类别、工艺、地区、材质、传承人、描述
"""


class RAGService:
    """RAG服务"""

    def __init__(self):
        self.image_extractor = ImageFeatureExtractor()
        self.text_extractor = TextFeatureExtractor()

    def retrieve_documents(self, query_text, query_image=None, top_k=5):
        """
        多模态检索相关文档

        Args:
            query_text: 文本查询
            query_image: 图片路径（可选）
            top_k: 返回数量

        Returns:
            list: 检索到的文档列表
        """
        image_feature = None
        text_feature = None

        if query_image:
            try:
                image_feature = self.image_extractor.extract(query_image)
            except Exception as e:
                logger.warning(f"[RAG] 图片特征提取失败: {e}")

        if query_text:
            try:
                text_feature = self.text_extractor.extract(query_text)
            except Exception as e:
                logger.warning(f"[RAG] 文本特征提取失败: {e}")

        if not query_text and not image_feature:
            return []

        try:
            results = multimodal_search(
                image_feature=image_feature,
                text_feature=text_feature,
                query_text=query_text,
                top_k=top_k,
            )
            return results
        except Exception as e:
            logger.error(f"[RAG] 检索失败: {e}")
            return []

    def build_prompt(self, query, documents):
        """
        构建RAG提示词

        Args:
            query: 用户问题
            documents: 检索到的文档列表

        Returns:
            str: 完整的提示词
        """
        if not documents:
            return f"用户问题：{query}\n\n资料：无相关资料\n\n请回答用户问题。"

        context_parts = []
        for i, doc in enumerate(documents, 1):
            doc_info = f"""资料{i}：
- 名称：{doc['name']}
- 类别：{doc['category']}
- 工艺：{doc['craft']}
- 地区：{doc['region']}
- 材质：{doc['material']}
- 传承人：{doc['inheritor']}
- 描述：{doc['description'][:300]}...
- 匹配度：{doc['score']:.2f}
"""
            context_parts.append(doc_info)

        context = "\n".join(context_parts)

        prompt = f"""用户问题：{query}

相关资料：
{context}

请根据以上资料回答用户的问题，引用资料中的具体信息。如果资料中没有相关内容，请说明"未找到相关资料"。"""

        return prompt

    def generate_answer(self, query, documents):
        """
        生成回答

        Args:
            query: 用户问题
            documents: 检索到的文档列表

        Returns:
            dict: {'answer': 回答文本, 'sources': 来源文档列表}
        """
        if not deepseek_client.is_available():
            return {
                'answer': '[错误] AI服务暂不可用，请检查API密钥配置',
                'sources': [],
                'success': False
            }

        prompt = self.build_prompt(query, documents)

        try:
            answer = deepseek_client.generate_response(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                max_tokens=2048,
                temperature=0.7
            )

            return {
                'answer': answer,
                'sources': documents,
                'success': True
            }

        except Exception as e:
            logger.error(f"[RAG] 生成回答失败: {e}")
            return {
                'answer': f'[错误] 生成回答失败: {str(e)}',
                'sources': documents,
                'success': False
            }

    def query(self, query_text, query_image=None, top_k=5):
        """
        完整的RAG查询流程

        Args:
            query_text: 文本查询
            query_image: 图片路径（可选）
            top_k: 检索数量

        Returns:
            dict: RAG查询结果
        """
        logger.info(f"[RAG] 查询: {query_text[:50]}...")

        documents = self.retrieve_documents(query_text, query_image, top_k)

        if not documents:
            return {
                'answer': '未找到相关的非遗资料，请尝试其他关键词。',
                'sources': [],
                'success': True
            }

        result = self.generate_answer(query_text, documents)

        logger.info(f"[RAG] 查询完成，检索到 {len(documents)} 条资料")

        return result


rag_service = RAGService()