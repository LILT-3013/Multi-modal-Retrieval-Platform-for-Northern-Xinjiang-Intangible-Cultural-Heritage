"""
北疆非遗多模态检索平台 - 数据库模型 & 示例数据

数据库表结构：
- HeritageItem: 非遗藏品表（存储藏品基本信息 + 预计算的特征向量）
"""
import os
import json
import base64
import numpy as np
from app import db


class HeritageItem(db.Model):
    """非遗藏品模型"""
    __tablename__ = 'heritage_items'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(100), nullable=False, comment='藏品名称')
    category = db.Column(db.String(50), nullable=False, comment='非遗类别')
    craft = db.Column(db.String(100), comment='工艺技法')
    region = db.Column(db.String(100), comment='产地/地区')
    material = db.Column(db.String(100), comment='材质')
    description = db.Column(db.Text, comment='详细描述')
    inheritor = db.Column(db.String(100), comment='传承人')
    image_filename = db.Column(db.String(255), comment='图片文件名')

    # 特征向量（以 JSON 字符串存储，运行时反序列化为 numpy 数组）
    image_feature = db.Column(db.Text, comment='图像特征向量（JSON）')
    text_feature = db.Column(db.Text, comment='文本特征向量（JSON）')

    def to_dict(self):
        """序列化为字典"""
        return {
            'id': self.id,
            'name': self.name,
            'category': self.category,
            'craft': self.craft,
            'region': self.region,
            'material': self.material,
            'description': self.description,
            'inheritor': self.inheritor,
            'image_filename': self.image_filename,
        }

    def set_image_feature(self, feature_array):
        """存储图像特征向量"""
        self.image_feature = json.dumps(feature_array.tolist())

    def get_image_feature(self):
        """读取图像特征向量"""
        if self.image_feature:
            return np.array(json.loads(self.image_feature), dtype=np.float32)
        return None

    def set_text_feature(self, feature_array):
        """存储文本特征向量"""
        self.text_feature = json.dumps(feature_array.tolist())

    def get_text_feature(self):
        """读取文本特征向量"""
        if self.text_feature:
            return np.array(json.loads(self.text_feature), dtype=np.float32)
        return None


def init_sample_data():
    """初始化示例非遗数据"""
    # 如果已有数据则跳过
    if HeritageItem.query.first() is not None:
        print("[数据库] 已有数据，跳过初始化")
        return

    print("[数据库] 初始化示例非遗数据...")

    sample_items = [
        {
            'name': '蒙古族皮雕马鞍',
            'category': '传统美术',
            'craft': '皮雕工艺',
            'region': '内蒙古呼和浩特市',
            'material': '牛皮、铜饰',
            'description': '蒙古族传统皮雕马鞍，采用优质牛皮雕刻精美图案，鞍桥饰有铜质装饰，体现了蒙古族精湛的皮革工艺和游牧文化传统。',
            'inheritor': '巴图',
            'image_filename': 'saddle_leather.jpg',
        },
        {
            'name': '蒙古族传统风箱',
            'category': '传统技艺',
            'craft': '木工与铁艺',
            'region': '内蒙古锡林郭勒盟',
            'material': '木材、皮革、铁',
            'description': '蒙古族传统手拉风箱，用于蒙古包内灶火鼓风。木质框架搭配皮革风囊和铁质拉杆，是游牧生活中不可或缺的工具。',
            'inheritor': '额尔敦',
            'image_filename': 'bellows_mongol.jpg',
        },
        {
            'name': '马头琴',
            'category': '传统音乐',
            'craft': '木雕与琴弓制作',
            'region': '内蒙古锡林郭勒盟',
            'material': '桑木、马尾、蟒皮',
            'description': '马头琴是蒙古族最具代表性的拉弦乐器，琴头雕有骏马造型，以马尾为弓弦，音色苍凉悠远，被列入国家级非物质文化遗产名录。',
            'inheritor': '齐·宝力高',
            'image_filename': 'matouqin.jpg',
        },
        {
            'name': '烫画（葫芦烙画）',
            'category': '传统美术',
            'craft': '烙烫工艺',
            'region': '内蒙古赤峰市',
            'material': '天然葫芦、电烙铁',
            'description': '在天然葫芦表面运用烙烫技法绘制山水花鸟图案，利用温度变化呈现出浓淡不同的褐色调，技艺精湛，富有北方民族特色。',
            'inheritor': '王连和',
            'image_filename': 'pyrography_gourd.jpg',
        },
        {
            'name': '二人台戏服',
            'category': '传统戏剧',
            'craft': '刺绣与裁缝',
            'region': '内蒙古乌兰察布市',
            'material': '丝绸、绸缎、金线',
            'description': '二人台是流行于内蒙古中西部地区的地方戏曲剧种。其戏服绣工精细，色彩艳丽，融合了蒙汉两族服饰特点，具有鲜明的地域特色。',
            'inheritor': '冯来锁',
            'image_filename': 'ertai_costume.jpg',
        },
        {
            'name': '蒙古族刺绣',
            'category': '传统美术',
            'craft': '手工刺绣',
            'region': '内蒙古通辽市',
            'material': '丝绸、棉布、丝线',
            'description': '蒙古族刺绣以精美图案和丰富色彩著称，常见云纹、花草、动物等纹样，多用于服饰、壁毯等装饰，展现了蒙古族女性的巧手与审美。',
            'inheritor': '那仁满都拉',
            'image_filename': 'mongol_embroidery.jpg',
        },
        {
            'name': '蒙古族银饰',
            'category': '传统美术',
            'craft': '银器錾刻',
            'region': '内蒙古鄂尔多斯市',
            'material': '白银、松石、珊瑚',
            'description': '蒙古族传统银饰以头饰、项圈、手镯为主，采用錾刻、镶嵌等工艺，镶嵌松石和珊瑚，造型华丽，是蒙古族婚嫁礼仪中的重要饰品。',
            'inheritor': '朝鲁门',
            'image_filename': 'mongol_silver.jpg',
        },
        {
            'name': '蒙古包制作技艺',
            'category': '传统技艺',
            'craft': '木工与毡艺',
            'region': '内蒙古呼伦贝尔市',
            'material': '柳木、羊毛毡、毛绳',
            'description': '蒙古包是蒙古族传统住所，由木制骨架（套脑、哈那、乌尼）和羊毛毡覆盖组成，可拆卸迁移，体现了游牧民族与自然和谐共生的智慧。',
            'inheritor': '达瓦',
            'image_filename': 'ger_yurt.jpg',
        },
        {
            'name': '剪纸（和林格尔剪纸）',
            'category': '传统美术',
            'craft': '剪纸',
            'region': '内蒙古呼和浩特市和林格尔县',
            'material': '红纸、剪刀',
            'description': '和林格尔剪纸是内蒙古地区最具代表性的民间剪纸艺术，题材多为花鸟鱼虫、飞禽走兽和民间故事，线条粗犷有力，风格质朴。',
            'inheritor': '段建珺',
            'image_filename': 'paper_cutting.jpg',
        },
        {
            'name': '蒙古族毛毡工艺',
            'category': '传统技艺',
            'craft': '擀毡工艺',
            'region': '内蒙古巴彦淖尔市',
            'material': '羊毛、水',
            'description': '蒙古族毛毡工艺是将羊毛通过水洗、擀压制成毡片的传统技艺，用于制作蒙古包覆盖毡、毡靴、毡垫等日用品，保暖耐用。',
            'inheritor': '格日乐',
            'image_filename': 'felt_craft.jpg',
        },
        {
            'name': '蒙古族弓箭制作技艺',
            'category': '传统技艺',
            'craft': '弓箭制作',
            'region': '内蒙古阿拉善盟',
            'material': '竹木、牛角、牛筋',
            'description': '蒙古族传统弓箭以竹木为弓胎，牛角贴面，牛筋缠绕，工艺复杂。蒙古族射箭传统悠久，那达慕大会上的射箭比赛传承至今。',
            'inheritor': '诺敏',
            'image_filename': 'mongol_bow.jpg',
        },
        {
            'name': '呼麦（喉音唱法）',
            'category': '传统音乐',
            'craft': '喉音演唱',
            'region': '内蒙古锡林郭勒盟',
            'material': '人声',
            'description': '呼麦是蒙古族独特的喉音演唱艺术，演唱者可同时发出两个或多个声部的声音，低沉浑厚的基音与清亮的高音交相辉映，被誉为"天籁之音"。',
            'inheritor': '胡格吉勒图',
            'image_filename': 'khoomei.jpg',
        },
    ]

    # 导入图像特征提取器（为示例数据预计算特征）
    from app.utils.image_feature import ImageFeatureExtractor
    from app.utils.text_feature import TextFeatureExtractor

    image_extractor = ImageFeatureExtractor()
    text_extractor = TextFeatureExtractor()

    for item_data in sample_items:
        item = HeritageItem(
            name=item_data['name'],
            category=item_data['category'],
            craft=item_data['craft'],
            region=item_data['region'],
            material=item_data['material'],
            description=item_data['description'],
            inheritor=item_data['inheritor'],
            image_filename=item_data['image_filename'],
        )

        # 预计算文本特征（基于名称+类别+工艺+地区+材质+描述）
        text_content = f"{item_data['name']} {item_data['category']} {item_data['craft']} {item_data['region']} {item_data['material']} {item_data['description']}"
        text_vec = text_extractor.extract(text_content)
        item.set_text_feature(text_vec)

        # 生成随机图像特征作为占位（实际使用时会替换为真实特征）
        import numpy as np
        dummy_image_feature = np.random.randn(2048).astype(np.float32)
        dummy_image_feature = dummy_image_feature / np.linalg.norm(dummy_image_feature)  # L2 归一化
        item.set_image_feature(dummy_image_feature)

        db.session.add(item)

    db.session.commit()
    print(f"[数据库] 初始化完成，共导入 {len(sample_items)} 条非遗数据")


def rebuild_all_features():
    """重建所有藏品的特征向量（当模型更新或新增数据时调用）"""
    from app.utils.image_feature import ImageFeatureExtractor
    from app.utils.text_feature import TextFeatureExtractor
    from config import Config

    items = HeritageItem.query.all()
    image_extractor = ImageFeatureExtractor()
    text_extractor = TextFeatureExtractor()

    for item in items:
        # 重建文本特征
        text_content = f"{item.name} {item.category} {item.craft} {item.region} {item.material} {item.description}"
        text_vec = text_extractor.extract(text_content)
        item.set_text_feature(text_vec)

        # 重建图像特征（如果有图片文件）
        if item.image_filename:
            img_path = os.path.join(Config.SAMPLE_IMAGES_DIR, item.image_filename)
            if os.path.exists(img_path):
                try:
                    img_vec = image_extractor.extract(img_path)
                    item.set_image_feature(img_vec)
                except Exception as e:
                    print(f"[警告] 处理图片失败 {item.image_filename}: {e}")

    db.session.commit()
    print(f"[数据库] 特征重建完成，共处理 {len(items)} 条记录")
