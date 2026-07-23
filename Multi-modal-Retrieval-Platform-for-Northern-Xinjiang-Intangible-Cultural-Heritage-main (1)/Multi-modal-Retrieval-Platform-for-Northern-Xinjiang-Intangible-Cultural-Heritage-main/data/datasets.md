# 非遗数据集资源汇总

## 一、北疆非遗相关数据集

### 1. 北疆文化资源数据库
- **来源**: 内蒙古自治区中华优秀传统文化传承弘扬重点实验室
- **规模**: 1864件文物数据、1351部古籍、1127件非物质文化遗产资源
- **链接**: http://m.toutiao.com/group/7444711722331521536/
- **说明**: 内部数据库，提供API接口，不对外公开下载

### 2. 北疆非遗数字馆
- **来源**: 内蒙古自治区文化和旅游厅
- **规模**: 350位传承人、300个非遗项目
- **链接**: http://nm.people.com.cn/BIG5/n2/2025/1027/c196689-41391877.html
- **说明**: 在线展示平台，可通过爬虫获取部分数据

## 二、通用文化遗产数据集

### 1. CulTi - Chinese Cultural Heritage Dataset
- **来源**: Xi'an Jiaotong-Liverpool University
- **规模**: 5,726 图像-文本对
- **主题**: 中国古代纺织品、敦煌壁画
- **论文**: https://arxiv.org/abs/2505.10921
- **特点**: 高质量标注，适合跨模态检索研究

### 2. eHeritage Dataset
- **来源**: 数字遗产保存项目
- **规模**: 多语言文本记录、音频叙述、图像内容
- **特点**: 支持多语言任务，适合跨模态学习

### 3. Chinese Intangible Cultural Heritage Dataset
- **来源**: 中国非遗保护中心
- **规模**: 国家级和省级非遗项目
- **特点**: 包含文本描述和分类信息

## 三、图像数据集

### 1. COCO (Common Objects in Context)
- **规模**: 330K 图像，1.5M 标注
- **链接**: https://cocodataset.org/
- **特点**: 通用图像数据集，可用于预训练

### 2. ImageNet
- **规模**: 14M 图像，21K 类别
- **链接**: https://www.image-net.org/
- **特点**: 大规模图像分类数据集

### 3. Visual Genome
- **规模**: 108K 图像，1.4M 物体标注
- **链接**: https://visualgenome.org/
- **特点**: 细粒度图像标注

## 四、中文文本数据集

### 1. Chinese Wikipedia
- **规模**: 约100万条目
- **链接**: https://dumps.wikimedia.org/zhwiki/
- **特点**: 可提取非遗相关条目

### 2. THULAC 文本数据集
- **来源**: 清华大学
- **特点**: 中文分词和词性标注数据集

### 3. CLUE (Chinese Language Understanding Evaluation)
- **链接**: https://github.com/CLUEbenchmark/CLUE
- **特点**: 中文NLP基准数据集

## 五、跨模态数据集

### 1. MS COCO Captions
- **规模**: 123K 图像，5句/图描述
- **链接**: https://cocodataset.org/#captions-2015
- **特点**: 图像-文本配对数据集

### 2. Flickr30K
- **规模**: 31K 图像，5句/图描述
- **链接**: https://shannon.cs.illinois.edu/DenotationGraph/
- **特点**: 英文描述，需翻译

### 3. Conceptual Captions
- **规模**: 3.3M 图像-文本对
- **链接**: https://ai.google.com/research/ConceptualCaptions/
- **特点**: 网络爬取的图像描述

## 六、非遗相关网站（可爬取）

### 官方网站
1. 中国非物质文化遗产网: https://www.ihchina.cn/
2. 内蒙古非物质文化遗产保护中心: http://www.nmgfy.gov.cn/
3. 内蒙古自治区文化和旅游厅: https://wlt.nmg.gov.cn/

### 百科网站
1. 维基百科非遗条目: https://zh.wikipedia.org/wiki/Category:%E4%B8%AD%E5%9B%BD%E9%9D%9E%E7%89%A9%E8%B4%A8%E6%96%87%E5%8C%96%E9%81%97%E4%BA%A7
2. 百度百科非遗分类: https://baike.baidu.com/category/view/1188

### 学术资源
1. CNKI非遗论文: https://search.cnki.net/
2. Google Scholar: https://scholar.google.com/

## 七、数据集获取建议

### 方案一：使用爬取脚本
```bash
python scripts/crawler.py --output data/crawled_data
```

### 方案二：手动收集
1. 访问上述网站搜索北疆非遗项目
2. 下载相关图片
3. 整理文本描述
4. 按照项目格式保存

### 方案三：使用通用数据集
1. 下载 CulTi、COCO 等数据集
2. 筛选与非遗相关的类别
3. 进行微调训练

## 八、数据格式说明

项目使用的JSON数据格式：

```json
{
  "name": "非遗项目名称",
  "category": "传统美术/传统技艺/传统音乐等",
  "craft": "工艺技法",
  "region": "内蒙古/呼和浩特等",
  "material": "材质",
  "description": "详细描述",
  "inheritor": "传承人",
  "image_filename": "图片文件名.jpg"
}
```