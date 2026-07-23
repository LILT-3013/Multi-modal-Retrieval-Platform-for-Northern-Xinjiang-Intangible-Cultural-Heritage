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
    # 如果已有数据，检查特征维度是否需要重建
    existing_item = HeritageItem.query.first()
    if existing_item is not None:
        print("[数据库] 检测到已有数据")
        # 检查特征维度是否为新的CLIP维度(512)
        needs_rebuild = False
        if existing_item.image_feature:
            try:
                img_feat = json.loads(existing_item.image_feature)
                if len(img_feat) != 512:
                    print("[数据库] 检测到旧维度图像特征，需要重建")
                    needs_rebuild = True
            except:
                needs_rebuild = True

        if existing_item.text_feature and not needs_rebuild:
            try:
                txt_feat = json.loads(existing_item.text_feature)
                if len(txt_feat) != 512:
                    print("[数据库] 检测到旧维度文本特征，需要重建")
                    needs_rebuild = True
            except:
                needs_rebuild = True

        if needs_rebuild:
            print("[数据库] 开始重建所有特征...")
            rebuild_all_features()
            return
        else:
            print("[数据库] 已有数据，特征维度正常，跳过初始化")
            return

    print("[数据库] 初始化示例非遗数据...")

    sample_items = [
        {
            'name': '蒙古族皮雕马鞍',
            'category': '传统美术',
            'craft': '皮雕工艺',
            'region': '内蒙古呼和浩特市',
            'material': '牛皮、铜饰',
            'description': '蒙古族传统皮雕马鞍是游牧民族马背文化的杰出代表，选用优质黄牛皮经过鞣制、雕刻、染色、抛光等数十道工序精制而成。鞍桥上雕刻着精美的卷草纹、云纹和盘肠纹等蒙古族传统图案，辅以铜质泡钉和金属饰件，既美观实用又承载着吉祥平安的美好寓意。皮雕马鞍不仅是骑乘工具，更是蒙古族皮革工艺、草原文化和游牧文明的结晶，被誉为"马背上的艺术"。',
            'inheritor': '巴图',
            'image_filename': 'saddle_leather.jpg',
        },
        {
            'name': '蒙古族传统风箱',
            'category': '传统技艺',
            'craft': '木工与铁艺',
            'region': '内蒙古锡林郭勒盟',
            'material': '木材、皮革、铁',
            'description': '蒙古族传统手拉风箱是蒙古包内灶台必备的鼓风工具，由木制方形箱体、皮革风囊和铁质拉杆组成。牧民通过拉动拉杆使风囊收缩扩张，将空气持续送入灶膛助燃。风箱的木料选用坚硬的榆木或桦木，风囊用整张羊皮缝制，拉杆与活门的铁件由当地铁匠手工锻打而成。这一古老的木工与皮艺结合的技艺，见证了游牧民族的生活智慧和草原灶台的烟火气息，是蒙古族传统民居文化中不可或缺的组成部分。',
            'inheritor': '额尔敦',
            'image_filename': 'bellows_mongol.jpg',
        },
        {
            'name': '马头琴',
            'category': '传统音乐',
            'craft': '木雕与琴弓制作',
            'region': '内蒙古锡林郭勒盟',
            'material': '桑木、马尾、蟒皮',
            'description': '马头琴是蒙古族最具代表性的拉弦乐器，因琴首雕刻马头造型而得名。琴身采用色木或桑木制作，共鸣箱蒙以蟒皮，弓弦由数百根马尾编成。马头琴音色深沉苍凉、悠扬婉转，既能表现万马奔腾的壮阔气势，又能诉说草原儿女的深情厚意。作为国家级非物质文化遗产，马头琴承载着蒙古族的音乐灵魂与草原文化精神，是游牧民族音乐艺术的瑰宝。著名演奏家齐·宝力高致力于马头琴的传承与创新。',
            'inheritor': '齐·宝力高',
            'image_filename': 'matouqin.jpg',
        },
        {
            'name': '烫画（葫芦烙画）',
            'category': '传统美术',
            'craft': '烙烫工艺',
            'region': '内蒙古赤峰市',
            'material': '天然葫芦、电烙铁',
            'description': '葫芦烙画又称烫画，是在天然葫芦表面运用烙铁高温烫灼产生的焦褐色变化来绘制图案的传统美术技艺。创作者以烙铁为笔，通过控制温度、力度和角度，在葫芦表面呈现出山水、花鸟、人物、书法等丰富题材，层次分明、古朴典雅。赤峰地区的葫芦烙画融合了北方民族粗犷豪放的审美风格与中原工笔画的细腻技法，题材多取材于蒙古族民间故事、草原风光和吉祥纹样，是独具特色的非遗手工艺。',
            'inheritor': '王连和',
            'image_filename': 'pyrography_gourd.jpg',
        },
        {
            'name': '二人台戏服',
            'category': '传统戏剧',
            'craft': '刺绣与裁缝',
            'region': '内蒙古乌兰察布市',
            'material': '丝绸、绸缎、金线',
            'description': '二人台是流行于内蒙古中西部及晋陕冀北部的地方戏曲剧种，融合了中原农耕文化与草原游牧文化的艺术特色。其戏服以鲜艳亮丽的绸缎为面料，采用苏绣与本地刺绣相结合的工艺，绣有龙凤、花卉、云纹等传统图案，色彩对比强烈、装饰繁复华丽。二人台戏服既吸收了晋剧、河北梆子等汉族戏曲服饰的特点，又融入了蒙古族服饰的装饰元素，体现了蒙汉文化交融的独特风格，是研究北方民族服饰文化的重要实物资料。',
            'inheritor': '冯来锁',
            'image_filename': 'ertai_costume.jpg',
        },
        {
            'name': '蒙古族刺绣',
            'category': '传统美术',
            'craft': '手工刺绣',
            'region': '内蒙古通辽市',
            'material': '丝绸、棉布、丝线',
            'description': '蒙古族刺绣是草原民族世代传承的手工艺术，以构图饱满、色彩浓烈、针法多样著称。常见纹样有盘肠纹、云纹、卷草纹、花卉纹和动物纹，寓意吉祥如意、福寿安康。刺绣广泛应用于蒙古袍、靴子、帽子、荷包、鞍具、壁毯等日常生活用品，是蒙古族妇女必备的巧手技艺。通辽地区的蒙古族刺绣保留了古老的传统针法，色彩上偏爱红、黄、蓝、绿等鲜艳明快的草原色系，图案风格粗犷豪放又不失细腻，是游牧民族审美情趣的生动体现。',
            'inheritor': '那仁满都拉',
            'image_filename': 'mongol_embroidery.jpg',
        },
        {
            'name': '蒙古族银饰',
            'category': '传统美术',
            'craft': '银器錾刻',
            'region': '内蒙古鄂尔多斯市',
            'material': '白银、松石、珊瑚',
            'description': '蒙古族银饰是北方游牧民族金属工艺的杰出代表，品类涵盖头饰、项圈、手镯、戒指、耳坠、银碗、银刀等。工匠以纯银为原料，运用錾刻、掐丝、镶嵌、锻造等精湛技艺，在银器表面雕刻出繁复精美的卷草纹、盘长纹和动物图案，并镶嵌绿松石、红珊瑚、玛瑙等宝石。鄂尔多斯银饰造型华丽厚重、工艺精湛，是蒙古族婚嫁礼仪中必不可少的贵重饰品，也是财富与身份的象征。蒙古族银器制作技艺体现了游牧民族对金属加工的高超水平和独特的审美追求。',
            'inheritor': '朝鲁门',
            'image_filename': 'mongol_silver.jpg',
        },
        {
            'name': '蒙古包制作技艺',
            'category': '传统技艺',
            'craft': '木工与毡艺',
            'region': '内蒙古呼伦贝尔市',
            'material': '柳木、羊毛毡、毛绳',
            'description': '蒙古包是蒙古族传统的流动居所，又称毡房、毡包，由木制骨架和羊毛毡覆盖两大部分组成，体现了游牧民族与自然和谐共生的生存智慧。其结构包括顶部的陶脑（天窗）、支撑的乌尼杆、围合的哈那墙以及木质门框，外层覆盖多层羊毛毡，用马鬃绳和驼毛绳捆扎固定。蒙古包易于搭建和拆卸，便于牧民逐水草而居的游牧生活，内部空间布局科学，冬暖夏凉、抗风挡雪。蒙古包制作技艺融合了木工、擀毡、绳索编织等多种传统手艺，是草原建筑文化和游牧文明的活化石。',
            'inheritor': '达瓦',
            'image_filename': 'ger_yurt.jpg',
        },
        {
            'name': '剪纸（和林格尔剪纸）',
            'category': '传统美术',
            'craft': '剪纸',
            'region': '内蒙古呼和浩特市和林格尔县',
            'material': '红纸、剪刀',
            'description': '和林格尔剪纸是内蒙古地区最具代表性的民间剪纸艺术，流传于呼和浩特市和林格尔县及周边地区。剪纸题材广泛，包括花鸟鱼虫、飞禽走兽、人物故事、吉祥图案和草原生活场景，尤以表现蒙古族风情的作品最具特色。和林格尔剪纸线条粗犷有力、造型夸张质朴、风格豪放大气，既有北方游牧民族的雄浑气势，又有中原农耕文化的细腻婉约。作品多用大红纸剪制，寓意喜庆吉祥，常用于年节装饰、婚嫁礼仪和民俗活动，是北方民间美术的重要组成部分。',
            'inheritor': '段建珺',
            'image_filename': 'paper_cutting.jpg',
        },
        {
            'name': '蒙古族毛毡工艺',
            'category': '传统技艺',
            'craft': '擀毡工艺',
            'region': '内蒙古巴彦淖尔市',
            'material': '羊毛、水',
            'description': '蒙古族毛毡工艺是将草原上的绵羊毛通过水洗、揉搓、擀压等工序制成密实毡片的古老技艺。擀毡是蒙古族传统手工艺中最重要的门类之一，毛毡用途广泛，可用于蒙古包的顶毡和围毡、毡靴、毡帽、毡垫、毡囊等日用品，保暖隔寒、结实耐用。巴彦淖尔地区的擀毡技艺保留了传统的手工制作方法，工匠们以手工弹毛、铺毛、洒水、卷毡、擀压，全凭经验和手感控制毡的厚薄与密度。毛毡上还常装饰有彩色刺绣图案，兼具实用与审美价值，是游牧文明的重要载体。',
            'inheritor': '格日乐',
            'image_filename': 'felt_craft.jpg',
        },
        {
            'name': '蒙古族弓箭制作技艺',
            'category': '传统技艺',
            'craft': '弓箭制作',
            'region': '内蒙古阿拉善盟',
            'material': '竹木、牛角、牛筋',
            'description': '蒙古族传统弓箭制作技艺是北方游牧民族军事与体育文化的珍贵遗产。角弓以优质竹木为弓胎，内外贴附牛角片，用牛筋缠绕固定，再施以天然胶漆粘合，工艺极其复杂精细。箭杆采用笔直的桦木或柳木，配以金属箭头和雕鹰尾羽，保证飞行稳定。蒙古族素有"骑射民族"之称，射箭是男儿三艺（摔跤、赛马、射箭）之一，那达慕大会上的射箭比赛传承至今。阿拉善地区的角弓制作保留了古法工艺，每张弓需经上百道工序历时数月完成，是游牧民族精湛手工艺和尚武精神的完美结合。',
            'inheritor': '诺敏',
            'image_filename': 'mongol_bow.jpg',
        },
        {
            'name': '呼麦（喉音唱法）',
            'category': '传统音乐',
            'craft': '喉音演唱',
            'region': '内蒙古锡林郭勒盟',
            'material': '人声',
            'description': '呼麦是蒙古族独有的喉音演唱艺术，演唱者运用特殊的发声技巧，可同时发出两个甚至多个声部的声音——低沉浑厚的基音与清亮透明的高音哨音同时存在，形成神奇的多声部效果。呼麦源于古代蒙古族先民模仿大自然声音的歌唱方式，被誉为"天籁之音"和"人声奇观"。锡林郭勒盟是呼麦艺术的重要传承地，演唱内容多与草原、山川、河流、动物相关，表达了游牧民族对大自然的敬畏与热爱。呼麦已被列入国家级非物质文化遗产名录，是人类声乐艺术的宝贵财富。',
            'inheritor': '胡格吉勒图',
            'image_filename': 'khoomei.jpg',
        },
    ]

    # 导入特征提取器
    from app.utils.image_feature import ImageFeatureExtractor
    from app.utils.text_feature import TextFeatureExtractor

    image_extractor = ImageFeatureExtractor()
    text_extractor = TextFeatureExtractor()

    # 第一步：收集所有文本，拟合 TF-IDF 词表（关键！）
    all_texts = []
    for item_data in sample_items:
        text_content = f"{item_data['name']} {item_data['category']} {item_data['craft']} {item_data['region']} {item_data['material']} {item_data['description']}"
        all_texts.append(text_content)

    # 用所有文档拟合 TF-IDF 词表，得到真正的 TF-IDF 特征
    text_features = text_extractor.fit_and_transform(all_texts)
    print(f"[文本特征] TF-IDF 词表构建完成，特征维度: {text_features.shape[1]}")

    # 第二步：创建藏品并写入特征
    for idx, item_data in enumerate(sample_items):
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

        # 使用真正的 TF-IDF 文本特征
        item.set_text_feature(text_features[idx])

        # 使用 CLIP 提取真实图像特征
        from config import Config
        img_path = os.path.join(Config.SAMPLE_IMAGES_DIR, item_data['image_filename'])
        if os.path.exists(img_path):
            try:
                img_vec = image_extractor.extract(img_path)
                item.set_image_feature(img_vec)
            except Exception as e:
                print(f"[警告] 处理图片失败 {item_data['image_filename']}: {e}")
                dummy_image_feature = np.random.randn(512).astype(np.float32)
                dummy_image_feature = dummy_image_feature / np.linalg.norm(dummy_image_feature)
                item.set_image_feature(dummy_image_feature)
        else:
            dummy_image_feature = np.random.randn(512).astype(np.float32)
            dummy_image_feature = dummy_image_feature / np.linalg.norm(dummy_image_feature)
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
