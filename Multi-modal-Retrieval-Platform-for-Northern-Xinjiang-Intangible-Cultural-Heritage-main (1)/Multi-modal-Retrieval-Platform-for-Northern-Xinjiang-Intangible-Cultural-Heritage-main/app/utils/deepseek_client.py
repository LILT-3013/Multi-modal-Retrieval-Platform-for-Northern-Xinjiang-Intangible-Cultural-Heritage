"""
北疆非遗多模态检索平台 - DeepSeek API客户端

DeepSeek API文档：https://platform.deepseek.com/
支持模型：deepseek-chat, deepseek-r1.5, deepseek-coder
"""

import os
import json
import requests
import logging

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """DeepSeek API客户端"""

    def __init__(self, api_key=None, base_url=None, model=None):
        self.api_key = api_key or os.environ.get('DEEPSEEK_API_KEY', '')
        self.base_url = base_url or os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com/v1')
        self.model = model or os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')

        if not self.api_key:
            logger.warning("[DeepSeek] 未配置API密钥，请设置DEEPSEEK_API_KEY环境变量")

    def chat_completion(self, messages, max_tokens=2048, temperature=0.7, stream=False):
        """
        调用DeepSeek聊天接口

        Args:
            messages: 消息列表，格式为 [{"role": "user/assistant/system", "content": "..."}]
            max_tokens: 最大响应token数
            temperature: 温度参数，0-1
            stream: 是否流式返回

        Returns:
            dict: API响应
        """
        if not self.api_key:
            return {
                'error': 'API密钥未配置',
                'message': '请设置DEEPSEEK_API_KEY环境变量'
            }

        url = f"{self.base_url}/chat/completions"

        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
        }

        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'stream': stream,
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"[DeepSeek] 请求失败: {e}")
            return {'error': str(e), 'message': 'DeepSeek API请求失败'}

    def generate_response(self, prompt, system_prompt=None, max_tokens=2048, temperature=0.7):
        """
        生成响应（简化接口）

        Args:
            prompt: 用户输入
            system_prompt: 系统提示词
            max_tokens: 最大响应token数
            temperature: 温度参数

        Returns:
            str: 生成的响应文本
        """
        messages = []

        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})

        messages.append({'role': 'user', 'content': prompt})

        result = self.chat_completion(messages, max_tokens, temperature)

        if 'error' in result:
            return f"[错误] {result.get('message', '未知错误')}"

        try:
            return result['choices'][0]['message']['content']
        except (KeyError, IndexError):
            logger.error(f"[DeepSeek] 响应格式异常: {result}")
            return "[错误] 响应格式异常"

    def is_available(self):
        """检查API是否可用"""
        if not self.api_key:
            return False

        try:
            test_message = [{'role': 'user', 'content': 'hello'}]
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'},
                json={'model': self.model, 'messages': test_message, 'max_tokens': 1},
                timeout=30
            )
            return response.status_code == 200
        except Exception:
            return False


deepseek_client = DeepSeekClient()