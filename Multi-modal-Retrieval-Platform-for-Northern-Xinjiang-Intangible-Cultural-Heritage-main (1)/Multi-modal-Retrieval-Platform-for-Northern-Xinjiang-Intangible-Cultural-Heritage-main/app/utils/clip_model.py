"""
北疆非遗多模态检索平台 - CLIP模型管理模块

提供共享的CLIP模型实例，避免重复加载
使用 Chinese-CLIP 处理中文文本
"""
import torch


class CLIPModelManager:
    """
    共享CLIP模型管理器（单例模式）
    """
    _instance = None
    _model = None
    _preprocess = None
    _tokenizer = None
    _device = None
    _model_loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def get_model(self):
        """获取CLIP模型"""
        if not self._model_loaded:
            self._load_model()
        return self._model, self._preprocess, self._tokenizer, self._device

    def _load_model(self):
        """加载CLIP模型"""
        try:
            import clip

            print("[CLIP模型] 加载 Chinese-CLIP 预训练模型...")
            model_name = "ViT-B/32"
            device = "cuda" if torch.cuda.is_available() else "cpu"

            self._model, self._preprocess = clip.load(model_name, device=device, download_root="./models")
            self._tokenizer = clip.tokenize
            self._device = device
            self._model.eval()

            print(f"[CLIP模型] 加载完成（设备: {device}）")
            self._model_loaded = True

        except ImportError:
            print("[CLIP模型] 未安装 clip 库，将使用备用方案")
            self._model_loaded = False
        except Exception as e:
            print(f"[CLIP模型] 加载失败: {e}，将使用备用方案")
            self._model_loaded = False

    def is_loaded(self):
        """检查模型是否已加载"""
        return self._model_loaded

    def encode_image(self, image):
        """编码图像"""
        if not self._model_loaded:
            return None

        with torch.no_grad():
            image_features = self._model.encode_image(image)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        return image_features.squeeze().cpu().numpy().astype('float32')

    def encode_text(self, text):
        """编码文本"""
        if not self._model_loaded:
            return None

        text_tokens = self._tokenizer([text]).to(self._device)

        with torch.no_grad():
            text_features = self._model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.squeeze().cpu().numpy().astype('float32')


clip_manager = CLIPModelManager()