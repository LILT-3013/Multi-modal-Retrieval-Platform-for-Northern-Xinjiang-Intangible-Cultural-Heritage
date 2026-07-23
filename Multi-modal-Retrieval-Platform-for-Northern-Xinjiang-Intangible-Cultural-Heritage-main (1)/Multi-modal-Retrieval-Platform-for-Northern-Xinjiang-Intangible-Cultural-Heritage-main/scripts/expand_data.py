"""
北疆非遗多模态检索平台 - 数据扩充脚本

功能：
1. 添加更多北疆非遗项目数据
2. 使用AI生成的描述文本
3. 生成对应的图像文件名（需手动下载图片）

使用方法：
python scripts/expand_data.py
"""

import os
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app, db
from app.database import HeritageItem
from app.utils.image_feature import ImageFeatureExtractor
from app.utils.text_feature import TextFeatureExtractor
from config import Config


def get_existing_names():
    """获取已有的非遗项目名称"""
    existing = HeritageItem.query.all()
    return {item.name for item in existing}


def add_new_items():
    """添加新的非遗项目"""
    existing_names = get_existing_names()

    new_items = [
        {
            'name': '蒙古族长调民歌',
            'category': '传统音乐',
            'craft': '民歌演唱',
            'region': '内蒙古锡林郭勒盟',
            'material': '人声',
            'description': '蒙古族长调民歌是蒙古族传统音乐的瑰宝，以其悠长的旋律、宽广的音域和独特的演唱风格著称。长调歌词多描绘草原风光、骏马牛羊、爱情生活和思乡之情，节奏自由舒缓，装饰音丰富多变。演唱者运用真假声交替、颤音等技巧，使歌声如同草原上的风一样绵延不绝。长调民歌不仅是蒙古族人民情感的表达，更是草原文化的重要载体，已被列入联合国人类非物质文化遗产代表作名录。',
            'inheritor': '宝音德力格尔',
            'image_filename': 'mongol_long_song.jpg',
        },
        {
            'name': '蒙古族搏克（摔跤）',
            'category': '传统体育',
            'craft': '摔跤技艺',
            'region': '内蒙古各地',
            'material': '摔跤服、摔跤鞋',
            'description': '搏克是蒙古族传统的摔跤运动，是那达慕大会"男儿三艺"之首。搏克比赛规则独特，选手身着特制的摔跤服（昭德格），腰间系红、蓝腰带，比赛不分体重级别，一跤定胜负。搏克不仅是力量的较量，更注重技巧和智慧，选手需运用勾、绊、推、拉等多种技法。搏克蕴含着蒙古族尚武精神和公平竞争的价值观，是草原民族体魄与精神的象征。',
            'inheritor': '巴雅尔巴特尔',
            'image_filename': 'mongol_wrestling.jpg',
        },
        {
            'name': '蒙古族赛马',
            'category': '传统体育',
            'craft': '马术技艺',
            'region': '内蒙古各地',
            'material': '赛马、马鞍',
            'description': '蒙古族赛马是那达慕大会的重要赛事，也是"男儿三艺"之一。赛马比赛距离通常为10公里、20公里或30公里，骑手多为少年儿童，赛马不分性别和年龄。蒙古族赛马不仅考验马匹的速度和耐力，更体现了骑手与马匹之间的默契配合。赛马是草原民族对速度与激情的追求，承载着蒙古族人民对马的深厚感情和对自由的向往。',
            'inheritor': '乌力吉',
            'image_filename': 'mongol_horse_racing.jpg',
        },
        {
            'name': '蒙古族奶食品制作技艺',
            'category': '传统技艺',
            'craft': '奶食品加工',
            'region': '内蒙古锡林郭勒盟',
            'material': '牛奶、羊奶、马奶',
            'description': '蒙古族奶食品制作技艺是游牧民族利用乳资源制作各类食品的传统技艺。主要产品包括奶豆腐、奶皮子、奶酪、奶油、奶酒等。制作过程包括挤奶、发酵、熬煮、晾晒等多道工序，全凭经验和手感控制温度和时间。奶食品营养丰富，是蒙古族人民日常饮食的重要组成部分，也是待客和祭祀的必备佳品。锡林郭勒草原的奶食品以其纯正的口感和丰富的营养闻名遐迩。',
            'inheritor': '萨仁高娃',
            'image_filename': 'mongol_dairy.jpg',
        },
        {
            'name': '蒙古族服饰制作技艺',
            'category': '传统技艺',
            'craft': '服装设计与制作',
            'region': '内蒙古鄂尔多斯市',
            'material': '丝绸、棉布、皮革',
            'description': '蒙古族服饰制作技艺是蒙古族传统服饰的设计、裁剪、缝制和装饰技艺的总称。蒙古族服饰包括蒙古袍、坎肩、靴子、帽子、头饰等，具有浓郁的民族特色。鄂尔多斯蒙古族服饰以其华丽的装饰和精湛的工艺著称，袍服宽大舒适，适合草原气候，领口、袖口和下摆装饰有精美的刺绣图案。头饰更是丰富多彩，银饰、珊瑚、松石等珠宝镶嵌其中，体现了蒙古族妇女的巧手和审美。',
            'inheritor': '琪琪格',
            'image_filename': 'mongol_clothing.jpg',
        },
        {
            'name': '蒙古族马具制作技艺',
            'category': '传统技艺',
            'craft': '马具制作',
            'region': '内蒙古通辽市',
            'material': '皮革、金属、木材',
            'description': '蒙古族马具制作技艺是制作马鞍、马笼头、马鞭、马镫等马具的传统工艺。马鞍制作最为复杂，需选用优质木材做鞍架，配以皮革鞍座和金属饰件，经过雕刻、打磨、缝制等数十道工序。通辽地区的马具制作技艺历史悠久，产品不仅实用坚固，而且装饰精美，体现了蒙古族工匠的高超技艺和对马文化的深刻理解。',
            'inheritor': '巴特尔',
            'image_filename': 'mongol_harness.jpg',
        },
        {
            'name': '蒙古族四胡制作技艺',
            'category': '传统技艺',
            'craft': '乐器制作',
            'region': '内蒙古兴安盟',
            'material': '木材、皮革、马尾',
            'description': '蒙古族四胡是蒙古族传统的弓弦乐器，因有四根弦而得名。四胡制作技艺包括选材、制坯、蒙皮、上弦等工序。琴杆选用色木或红木，共鸣箱蒙以蟒皮或羊皮，琴弦和弓毛均用马尾制成。兴安盟是四胡艺术的重要传承地，四胡音色明亮悠扬，既能独奏也能伴奏，是蒙古族民间音乐不可或缺的乐器。',
            'inheritor': '赵双虎',
            'image_filename': 'mongol_sihu.jpg',
        },
        {
            'name': '蒙古族祭敖包',
            'category': '民俗',
            'craft': '祭祀仪式',
            'region': '内蒙古各地',
            'material': '石头、经幡、祭品',
            'description': '祭敖包是蒙古族传统的祭祀活动，敖包是用石头堆成的圆形祭坛，象征着神山或祖先的灵魂。祭祀仪式通常在每年农历五月或七月举行，牧民们身着盛装，携带奶食品、酒水等祭品，来到敖包前进行祭拜。仪式包括献哈达、洒圣水、绕敖包转三圈等环节，祈求风调雨顺、人畜兴旺。祭敖包不仅是宗教仪式，更是蒙古族人民凝聚民族情感、传承文化传统的重要活动。',
            'inheritor': '道尔吉',
            'image_filename': 'mongol_oboo.jpg',
        },
        {
            'name': '蒙古族那达慕大会',
            'category': '民俗',
            'craft': '传统盛会',
            'region': '内蒙古各地',
            'material': '赛马、摔跤、射箭器材',
            'description': '那达慕大会是蒙古族最盛大的传统节日，意为"娱乐"或"游戏"。大会通常在每年夏季举行，为期3-7天。主要活动包括摔跤、赛马、射箭"男儿三艺"比赛，以及歌舞表演、物资交流等。那达慕大会是蒙古族人民展示体魄和才艺的舞台，也是各民族交流融合的盛会。那达慕承载着蒙古族的历史文化、价值观念和生活方式，是中华民族多元文化的重要组成部分。',
            'inheritor': '集体传承',
            'image_filename': 'mongol_nadamu.jpg',
        },
        {
            'name': '蒙古族婚礼',
            'category': '民俗',
            'craft': '婚俗仪式',
            'region': '内蒙古鄂尔多斯市',
            'material': '婚礼服饰、哈达、礼品',
            'description': '蒙古族婚礼是蒙古族传统婚俗的集中体现，程序复杂、仪式隆重。鄂尔多斯蒙古族婚礼最为典型，包括提亲、定亲、送彩礼、迎亲、婚礼仪式等环节。婚礼当天，新郎身着盛装，骑马前往新娘家迎亲，经过唱歌对答、抢亲等传统仪式后，将新娘接回。婚礼上还会举行盛大的宴会和歌舞表演，亲朋好友欢聚一堂，共同祝福新人。蒙古族婚礼不仅是个人的喜事，更是展示民族文化和传统美德的重要场合。',
            'inheritor': '集体传承',
            'image_filename': 'mongol_wedding.jpg',
        },
        {
            'name': '蒙古族马头琴音乐',
            'category': '传统音乐',
            'craft': '器乐演奏',
            'region': '内蒙古呼伦贝尔市',
            'material': '马头琴',
            'description': '蒙古族马头琴音乐是蒙古族传统器乐艺术的代表，马头琴以其独特的音色和丰富的表现力著称。演奏曲目包括传统民歌改编、史诗片段和现代创作，既能表现草原的辽阔壮美，又能传达细腻的情感。呼伦贝尔地区的马头琴音乐保留了传统演奏技法，同时融入了现代音乐元素，使这一古老乐器焕发新的生命力。马头琴音乐是蒙古族音乐文化的灵魂，也是世界音乐宝库中的瑰宝。',
            'inheritor': '李波',
            'image_filename': 'matouqin_music.jpg',
        },
        {
            'name': '蒙古族剪纸',
            'category': '传统美术',
            'craft': '剪纸',
            'region': '内蒙古赤峰市',
            'material': '纸张、剪刀',
            'description': '蒙古族剪纸是蒙古族民间美术的重要组成部分，题材广泛，包括动物、人物、吉祥图案和生活场景等。赤峰地区的蒙古族剪纸融合了蒙古族传统图案和汉族剪纸技法，线条流畅、造型生动，具有浓郁的民族特色。剪纸作品常用于装饰蒙古包、门窗和衣物，是蒙古族人民美化生活、表达情感的重要方式。',
            'inheritor': '娜仁',
            'image_filename': 'mongol_paper_cut.jpg',
        },
        {
            'name': '蒙古族刺绣毡绣',
            'category': '传统美术',
            'craft': '毡绣工艺',
            'region': '内蒙古乌兰察布市',
            'material': '羊毛毡、丝线',
            'description': '蒙古族毡绣是在羊毛毡上进行刺绣的传统工艺，是蒙古族刺绣的独特形式。毡绣作品色彩鲜艳、图案精美，常用于装饰蒙古包内壁、地毯和日用品。乌兰察布地区的毡绣技艺历史悠久，图案题材包括花卉、动物、吉祥纹样等，体现了蒙古族人民对美好生活的向往和独特的审美情趣。',
            'inheritor': '乌云',
            'image_filename': 'mongol_felt_embroidery.jpg',
        },
        {
            'name': '蒙古族木雕',
            'category': '传统美术',
            'craft': '木雕工艺',
            'region': '内蒙古兴安盟',
            'material': '木材',
            'description': '蒙古族木雕是蒙古族传统雕刻艺术的重要门类，主要用于雕刻蒙古包构件、家具、乐器和装饰品。兴安盟地区的木雕技艺以其精湛的工艺和独特的风格著称，雕刻题材包括动物、人物、吉祥图案等。木雕作品不仅具有实用价值，更是艺术珍品，体现了蒙古族工匠的高超技艺和丰富想象力。',
            'inheritor': '白音',
            'image_filename': 'mongol_wood_carving.jpg',
        },
        {
            'name': '蒙古族皮艺',
            'category': '传统技艺',
            'craft': '皮革加工',
            'region': '内蒙古包头市',
            'material': '牛皮、羊皮',
            'description': '蒙古族皮艺是蒙古族传统皮革加工技艺的总称，包括鞣制、裁剪、缝制、雕刻等工序。包头地区的皮艺历史悠久，产品包括皮靴、皮帽、皮袋、马鞍等，既实用又美观。蒙古族皮艺体现了游牧民族对皮革资源的充分利用和精湛的加工技艺，是草原文化的重要组成部分。',
            'inheritor': '查干',
            'image_filename': 'mongol_leather_craft.jpg',
        },
    ]

    image_extractor = ImageFeatureExtractor()
    text_extractor = TextFeatureExtractor()

    added_count = 0
    for item_data in new_items:
        if item_data['name'] in existing_names:
            print(f"[跳过] 已存在: {item_data['name']}")
            continue

        text_content = f"{item_data['name']} {item_data['category']} {item_data['craft']} {item_data['region']} {item_data['material']} {item_data['description']}"
        text_vec = text_extractor.extract(text_content)

        img_path = os.path.join(Config.SAMPLE_IMAGES_DIR, item_data['image_filename'])
        if os.path.exists(img_path):
            try:
                img_vec = image_extractor.extract(img_path)
            except Exception as e:
                print(f"[警告] 图片特征提取失败 {item_data['image_filename']}: {e}")
                img_vec = np.random.randn(512).astype(np.float32)
                img_vec = img_vec / np.linalg.norm(img_vec)
        else:
            import numpy as np
            img_vec = np.random.randn(512).astype(np.float32)
            img_vec = img_vec / np.linalg.norm(img_vec)
            print(f"[提示] 图片不存在，使用随机特征: {item_data['image_filename']}")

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

        item.set_text_feature(text_vec)
        item.set_image_feature(img_vec)
        db.session.add(item)

        added_count += 1
        print(f"[成功] 添加: {item_data['name']}")

    if added_count > 0:
        db.session.commit()
        print(f"\n[完成] 共添加 {added_count} 条新数据")
    else:
        print("[完成] 没有新数据需要添加")


def generate_image_urls():
    """生成图片下载URL"""
    image_urls = [
        {'filename': 'mongol_long_song.jpg', 'search_query': '蒙古族长调民歌 演唱'},
        {'filename': 'mongol_wrestling.jpg', 'search_query': '蒙古族搏克 摔跤'},
        {'filename': 'mongol_horse_racing.jpg', 'search_query': '蒙古族赛马'},
        {'filename': 'mongol_dairy.jpg', 'search_query': '蒙古族奶食品 奶豆腐'},
        {'filename': 'mongol_clothing.jpg', 'search_query': '蒙古族服饰 蒙古袍'},
        {'filename': 'mongol_harness.jpg', 'search_query': '蒙古族马具 马鞍'},
        {'filename': 'mongol_sihu.jpg', 'search_query': '蒙古族四胡 乐器'},
        {'filename': 'mongol_oboo.jpg', 'search_query': '蒙古族祭敖包'},
        {'filename': 'mongol_nadamu.jpg', 'search_query': '那达慕大会'},
        {'filename': 'mongol_wedding.jpg', 'search_query': '蒙古族婚礼'},
        {'filename': 'matouqin_music.jpg', 'search_query': '马头琴演奏'},
        {'filename': 'mongol_paper_cut.jpg', 'search_query': '蒙古族剪纸'},
        {'filename': 'mongol_felt_embroidery.jpg', 'search_query': '蒙古族毡绣'},
        {'filename': 'mongol_wood_carving.jpg', 'search_query': '蒙古族木雕'},
        {'filename': 'mongol_leather_craft.jpg', 'search_query': '蒙古族皮艺'},
    ]

    output_file = os.path.join(Config.SAMPLE_IMAGES_DIR, 'image_urls.txt')
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in image_urls:
            f.write(f"{item['filename']}\t{item['search_query']}\n")

    print(f"[完成] 图片搜索关键词已保存到: {output_file}")


def main():
    app = create_app()
    with app.app_context():
        print("[数据扩充] 开始添加新的非遗项目...")
        print("=" * 50)

        add_new_items()
        generate_image_urls()


if __name__ == '__main__':
    main()