import json
import random
from pathlib import Path
import jieba

def augment_text(text):
    words = list(jieba.cut(text))
    
    synonyms = {
        "央行": ["中国人民银行", "央妈"],
        "加息": ["上调利率", "升息"],
        "降息": ["下调利率", "减息"],
        "A股": ["沪深股市", "内地股市"],
        "人民币": ["RMB", "人民币元"],
        "增长": ["上升", "增加", "上涨"],
        "下降": ["下跌", "减少", "回落"],
        "发布": ["公布", "披露"],
        "业绩": ["财报", "收益"],
        "投资": ["理财", "投入"],
        "市场": ["行情", "走势"],
    }
    
    insert_words = ["大幅", "小幅", "持续", "短期", "长期", "近期", "预计"]
    
    new_words = []
    for word in words:
        if random.random() < 0.2 and word in synonyms:
            new_words.append(random.choice(synonyms[word]))
        else:
            new_words.append(word)
        
        if random.random() < 0.05:
            new_words.append(random.choice(insert_words))
    
    return "".join(new_words)

def format_data(use_augmentation=True):
    ROOT = Path(__file__).resolve().parents[1]
    
    crawled = []
    try:
        with open(ROOT / "data" / "finance_news_crawled.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                crawled.append(json.loads(line))
    except:
        print("未找到爬取数据，将生成模拟数据")
        crawled = []
    
    all_data = []
    category_map = {
        "货币政策": 0, "股市": 1, "外汇": 2, "公司": 3,
        "国际": 4, "科技": 5, "理财": 6, "基金": 6, "银行": 6, "保险": 6
    }
    
    for item in crawled:
        section = item.get("section", "其他")
        label = category_map.get(section, 7)
        all_data.append({
            "text": item["title"],
            "label": label,
            "source": "crawled"
        })
    
    if use_augmentation and len(crawled) > 0:
        augmented_count = 0
        for item in crawled:
            if random.random() < 0.5:
                section = item.get("section", "其他")
                label = category_map.get(section, 7)
                all_data.append({
                    "text": augment_text(item["title"]),
                    "label": label,
                    "source": "augmented"
                })
                augmented_count += 1
        print(f"数据增强: {augmented_count} 条")
    
    generated_data = generate_fake_finance_news(5000)
    all_data.extend(generated_data)
    
    random.shuffle(all_data)
    
    unique_texts = {}
    filtered_data = []
    for item in all_data:
        if item["text"] not in unique_texts:
            unique_texts[item["text"]] = True
            filtered_data.append(item)
    
    print(f"去重后共 {len(filtered_data)} 条数据")
    
    label_counts = [0] * 8
    for item in filtered_data:
        label_counts[item["label"]] += 1
    print("类别分布:")
    for i, count in enumerate(label_counts):
        labels = ["货币政策", "股市", "外汇", "公司业绩", "国际金融", "金融科技", "理财保险", "其他"]
        print(f"  {labels[i]}: {count}条")
    
    train_size = int(len(filtered_data) * 0.7)
    val_size = int(len(filtered_data) * 0.15)
    
    splits_dir = ROOT / "data" / "splits"
    splits_dir.mkdir(exist_ok=True, parents=True)
    
    for split, data in [("train", filtered_data[:train_size]), ("val", filtered_data[train_size:train_size+val_size]), ("test", filtered_data[train_size+val_size:])]:
        with open(splits_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"{split}: {len(data)} 条")

def generate_fake_finance_news(num_samples):
    data = []
    
    titles = {
        0: [
            "央行上调25个基点", "央行下调50个基点", "央行维持利率不变",
            "央行宣布上调利率", "央行宣布下调存款准备金率",
            "逆回购操作规模500亿", "MLF操作规模1000亿",
            "存款准备金率下调0.5个百分点", "货币政策稳健中性",
            "中国人民银行宣布降息", "CPI数据上升", "PPI数据下降",
            "GDP稳定增长", "公开市场操作3000亿", "SLF操作规模"
        ],
        1: [
            "A股高开", "沪指低开", "深成指上涨", "创业板指下跌",
            "沪深300震荡", "新能源板块领涨", "半导体板块领跌",
            "金融板块走强", "消费板块调整", "医药板块波动",
            "美联储议息影响市场", "CPI数据公布", "GDP公布",
            "茅台股价大涨", "宁德时代股价大跌", "比亚迪股价创新高",
            "A股成交量放大", "港股成交量萎缩", "北向资金净流入",
            "北向资金净流出", "隆基绿能股价反弹"
        ],
        2: [
            "人民币汇率走强", "人民币汇率走弱", "人民币汇率波动",
            "美元升值", "欧元贬值", "日元上涨", "英镑下跌",
            "外汇储备增加", "外汇储备减少", "黄金价格上涨",
            "白银价格下跌", "铜价波动", "原油价格上涨",
            "原油价格震荡", "美元指数走强", "欧元指数走弱"
        ],
        3: [
            "腾讯发布财报", "阿里发布季报", "华为发布年报",
            "字节业绩超预期", "美团净利润增长", "京东营收下滑",
            "小米拟并购", "公司重组消息", "股票回购",
            "增发公告", "腾讯股价创新高", "阿里股价暴跌",
            "互联网行业景气度上升", "新能源增速放缓", "半导体行业分析"
        ],
        4: [
            "美联储宣布加息", "欧央行降息", "日本央行维持利率",
            "美国经济复苏", "欧洲经济衰退", "日本经济放缓",
            "全球市场震荡", "G7会议召开", "IMF发布报告",
            "世界银行会议", "美国CPI上升", "欧洲失业率下降",
            "联合国经济论坛", "全球通胀数据", "新兴市场分析"
        ],
        5: [
            "区块链技术应用", "AI技术落地", "大数据创新",
            "云计算发展", "数字人民币试点扩大", "数字人民币应用场景",
            "金融科技监管", "金融科技创新", "蚂蚁布局AI",
            "腾讯布局区块链", "京东金融科技", "AI风控",
            "大数据投顾", "AI营销", "金融数字化转型"
        ],
        6: [
            "基金收益率上升", "理财产品收益率下降", "债券收益率稳定",
            "保险热销", "存款推荐", "黄金配置", "养老金入市",
            "养老金投资", "稳健型理财收益高", "进取型理财风险低",
            "平衡型理财产品", "银行存款降息", "银行贷款利率上调",
            "基金净值更新", "保险产品推荐", "理财收益排行"
        ],
        7: [
            "金融市场综述", "金融市场展望", "金融市场分析",
            "财经新闻速览", "财经新闻热点", "财经新闻回顾",
            "宏观经济解读", "行业分析报告", "政策解读",
            "专家解读", "专家预测", "专家分析",
            "市场评论", "行业动态", "财经观察"
        ]
    }
    
    all_titles = []
    for label, title_list in titles.items():
        all_titles.extend([(t, label) for t in title_list])
    
    for _ in range(num_samples):
        title, label = random.choice(all_titles)
        data.append({"text": title, "label": label, "source": "generated"})
    
    return data

if __name__ == "__main__":
    format_data()