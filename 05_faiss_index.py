import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def load_sample_data():
    """加载示例文本数据（生成足够数量用于演示各种索引类型）"""
    base_chunks = [
        "RAG（Retrieval-Augmented Generation）是一种将信息检索与生成模型相结合的技术。",
        "文档加载是 RAG 的第一步，需要将各种格式的文档转换为文本。",
        "文本分块是 RAG 的关键步骤，将长文档分割成适合处理的小块。",
        "Embedding 将文本转换为向量，使计算机能够理解文本的语义。",
        "向量索引用于存储和检索向量，常用的有 FAISS、Chroma、Milvus 等。",
        "FAISS 是 Facebook 开源的高效向量检索库，支持多种索引类型。",
        "Chroma 是一个轻量级的向量数据库，适合快速原型开发。",
        "Milvus 是一个生产级的向量数据库，支持分布式部署。",
        "检索阶段将用户查询转换为向量，在向量数据库中搜索最相似的文本块。",
        "生成阶段将检索到的上下文与用户查询一起输入到 LLM 生成回答。",
        "文档解析工具包括 LlamaParse、PyPDF2、pdfplumber 等。",
        "sentence-transformers 是常用的 Embedding 库，提供多种预训练模型。",
        "Pinecone 是一个托管的向量数据库服务，无需自己维护基础设施。",
        "Weaviate 是一个开源的向量搜索引擎，支持多种数据类型。",
        "Qdrant 是一个用 Rust 编写的向量数据库，性能优异。",
        "Elasticsearch 也支持向量搜索，适合混合检索场景。",
        "Redis 可以通过 RedisVL 模块实现向量搜索功能。",
        "ScaNN 是 Google 开源的向量搜索库，速度很快。",
        "Annoy 是 Spotify 开源的近似最近邻搜索库。",
        "HNSW 是一种常用的近似最近邻搜索算法，很多向量数据库都在使用。",
        "IVF 是倒排文件索引，通过聚类加速搜索。",
        "PQ 乘积量化通过压缩向量来减少内存占用。",
        "Flat 索引是暴力搜索，精度最高但速度最慢。",
        "余弦相似度常用于衡量两个向量的语义相似度。",
        "欧氏距离也可以用来衡量向量之间的差异。",
        "内积相似度适用于已经归一化的向量。",
        "向量归一化可以将向量长度变为 1，便于计算相似度。",
        "Top-K 检索返回最相似的 K 个结果。",
        "MMR 最大边际相关性可以在相关性和多样性之间取得平衡。",
        "混合检索结合了关键词检索和语义检索的优点。",
        "BM25 是经典的关键词检索算法，效果很好。",
        "TF-IDF 用于衡量词在文档中的重要程度。",
        "倒排索引是关键词检索的核心数据结构。",
        "语义检索可以理解用户查询的真正含义。",
        "查询改写可以将用户的问题改写为更适合检索的形式。",
        "查询扩展可以增加查询的相关词，提高召回率。",
        "重排序（Rerank）可以对初次检索结果进行二次排序，提高精度。",
        "Cohere Rerank 是常用的重排序服务。",
        "BGE Reranker 是开源的中文重排序模型。",
        "上下文窗口限制了 LLM 可以处理的文本长度。",
        "分块策略影响检索的准确率和召回率。",
        "chunk_size 太大会导致检索精度下降，太小会丢失上下文。",
        "chunk_overlap 可以保持上下文的连续性。",
        "语义分块根据语义变化来分割文本，更自然。",
        "递归分块按多种分隔符递归分割，是最常用的策略。",
        "句子分块按句子边界分割，保持语义完整性。",
        "字符分块最简单，但可能会切断句子。",
        "Token 分块按 token 数量分割，更符合 LLM 的处理方式。",
        "元数据可以附加在文本块上，用于过滤和排序。",
        "文档的标题、作者、日期等都可以作为元数据。",
        "结构化数据（如表格）的分块需要特殊处理。",
        "多模态文档（含图片、视频）需要额外的处理步骤。",
        "OCR 可以将扫描文档转换为可编辑的文本。",
        "LlamaParse 支持解析表格和列表结构。",
        "PDF 是二进制格式，需要专门的工具来解析。",
        "Markdown 是纯文本格式，结构清晰，易于处理。",
        "HTML 需要解析标签并提取正文内容。",
        "DOCX 是微软 Word 的格式，支持复杂的排版。",
        "PPTX 是演示文稿格式，内容通常比较简洁。",
        "电子表格（Excel、CSV）处理时需要考虑单元格结构。",
        "JSON 格式数据可以直接读取和处理。",
        "向量数据库可以持久化存储向量数据。",
        "索引可以加速检索，但会占用额外的存储空间。",
        "训练索引需要一定的时间和计算资源。",
        "增量索引可以动态添加新的向量。",
        "删除向量时需要注意索引的更新。",
        "批量导入比逐条导入效率更高。",
        "GPU 可以加速向量检索的计算。",
        "CPU 版本的 FAISS 更易于部署。",
        "分布式向量数据库可以水平扩展。",
        "副本机制可以提高向量数据库的可用性。",
        "分片可以将数据分散到多个节点上。",
        "一致性模型影响数据的实时性。",
        "最终一致性在大规模系统中很常见。",
        "强一致性保证数据的实时准确。",
        "向量数据库的性能指标包括 QPS、延迟、召回率。",
        "QPS 是每秒查询数，衡量系统的吞吐量。",
        "延迟是查询响应时间，衡量系统的速度。",
        "召回率是相关结果被检索到的比例。",
        "准确率是检索结果中相关结果的比例。",
        "F1 值是准确率和召回率的调和平均。",
        "NDCG 是衡量排序质量的常用指标。",
        "MRR 是平均倒数排名，衡量第一个相关结果的位置。",
        "评估检索质量需要标注好的测试数据集。",
        "BEIR 是一个通用的向量检索基准测试集。",
        "MTEB 是一个大规模的文本嵌入基准测试。",
        "选择 Embedding 模型需要考虑维度、速度、质量。",
        "all-MiniLM-L6-v2 是轻量级模型，速度快。",
        "all-mpnet-base-v2 质量更好，但速度稍慢。",
        "bge-large-zh 是中文效果很好的开源模型。",
        "text-embedding-ada-002 是 OpenAI 的 Embedding 服务。",
        "多语言模型可以处理多种语言的文本。",
        "领域微调的 Embedding 在特定领域效果更好。",
        "对比学习是训练 Embedding 模型的常用方法。",
        "三元组损失是对比学习中常用的损失函数。",
        "对比损失也是常用的损失函数之一。",
        "SimCSE 是一种简单的对比学习句子嵌入方法。",
        "预训练模型可以在下游任务上微调。",
        "微调可以提高 Embedding 在特定领域的效果。",
        "硬负样本可以提高 Embedding 模型的区分度。",
        "难例挖掘是训练中的重要技巧。",
        "数据增强可以扩充训练数据。",
        "反翻译是一种常用的数据增强方法。",
        "回译也是数据增强的一种方式。",
        "同义词替换可以增加文本的多样性。",
        "随机删除可以提高模型的鲁棒性。",
        "随机插入也可以用于数据增强。",
        "向量压缩技术可以减少存储和计算开销。",
        "标量量化每个维度单独量化，精度较低。",
        "乘积量化将向量分成子向量分别量化。",
        "OPQ 是优化后的乘积量化，效果更好。",
        "二值哈希将向量转换为二进制码，检索速度极快。",
        "SimHash 可以用于文本去重。",
        "MinHash 可以快速估计集合的相似度。",
        "LSH 局部敏感哈希是一种近似最近邻方法。",
        "KD 树是一种多维空间的数据结构。",
        "球树可以更好地处理高维数据。",
        "R 树常用于空间数据库的索引。",
        "图神经网络在向量检索中也有应用。",
        "知识图谱可以增强 RAG 的推理能力。",
        "图数据库（如 Neo4j）可以存储知识图谱。",
        "实体链接将文本中的实体链接到知识库。",
        "关系抽取从文本中提取实体之间的关系。",
        "多跳推理可以回答需要多步推导的问题。",
        "思维链提示可以引导模型逐步推理。",
        "自我一致性通过多次采样投票提高准确率。",
        "检索增强生成结合了检索和生成的优点。",
        "Open-Retrieval QA 是开放域问答任务。",
        "抽取式 QA 直接从文本中提取答案。",
        "生成式 QA 由模型生成自然语言答案。",
        "阅读理解是 QA 系统的基础能力。",
        "SQuAD 是著名的阅读理解数据集。",
        "HotpotQA 是多跳问答数据集。",
        "TriviaQA 是大规模的问答数据集。",
        "Natural Questions 是 Google 发布的问答数据集。",
        "MS MARCO 是微软发布的大规模问答数据集。",
        "评估问答系统需要人工标注或自动指标。",
        "BLEU 是机器翻译中常用的评估指标。",
        "ROUGE 是文本摘要中常用的评估指标。",
        "METEOR 考虑了同义词和词干匹配。",
        "BERTScore 使用 BERT 计算相似度。",
        "BARTScore 基于生成模型评估文本质量。",
        "人工评估虽然慢，但结果更可靠。",
        "用户反馈可以持续改进 RAG 系统。",
        "在线学习可以根据用户反馈实时更新模型。",
        "A/B 测试用于比较不同方案的效果。",
        "灰度发布可以降低新功能上线的风险。",
        "监控系统可以及时发现性能问题。",
        "日志记录有助于排查和调试问题。",
        "错误分析可以找到系统的薄弱环节。",
        "迭代优化是提高系统质量的有效方法。",
        "RAG 的成本包括计算成本和存储成本。",
        "Embedding 的成本取决于模型大小和数据量。",
        "向量数据库的成本包括存储和查询费用。",
        "LLM 调用成本通常是按 token 计费的。",
        "缓存可以减少重复计算，降低成本。",
        "批量处理可以提高效率，降低单位成本。",
        "模型蒸馏可以用小模型模拟大模型。",
        "量化可以减少模型大小和计算量。",
        "剪枝可以去除模型中不重要的参数。",
        "推理优化可以提高 LLM 的响应速度。",
        "KV 缓存可以加速自回归生成。",
        "批量推理可以提高吞吐量。",
        "流式输出可以让用户更快看到结果。",
        "RAG 的安全性也很重要。",
        "提示注入是一种常见的攻击方式。",
        "数据泄露可能导致敏感信息暴露。",
        "内容过滤可以防止生成有害内容。",
        "访问控制确保只有授权用户能访问。",
        "数据加密保护数据的机密性。",
        "审计日志记录系统的操作历史。",
        "合规性要求因行业和地区而异。",
        "GDPR 是欧盟的数据保护法规。",
        "CCPA 是加州的消费者隐私法案。",
        "国内也有数据安全法和个人信息保护法。",
        "RAG 在企业中有很多应用场景。",
        "智能客服可以自动回答常见问题。",
        "知识管理帮助员工快速找到所需信息。",
        "文档问答可以直接从文档中提取答案。",
        "代码助手可以帮助开发者编写和调试代码。",
        "法律文档审查可以提高工作效率。",
        "医疗问答可以辅助医生诊断。",
        "教育辅导可以提供个性化的学习体验。",
        "金融研报分析帮助投资者快速了解市场。",
        "法律合同审查可以发现潜在的风险。",
        "专利检索帮助研究人员了解现有技术。",
        "论文综述可以快速了解一个研究领域。",
        "RAG 的未来发展方向很多。",
        "多模态 RAG 可以处理文本、图片、视频等多种形式。",
        "Agent 结合 RAG 可以执行更复杂的任务。",
        "图谱增强 RAG 可以提高推理能力。",
        "端到端训练的检索生成模型可能成为趋势。",
        "小模型配合 RAG 可以达到接近大模型的效果。",
        "私有化部署让企业可以完全掌控数据。",
        "开源生态让 RAG 技术更加普及。",
        "RAG 是一个快速发展的领域，持续学习很重要。"
    ]
    return base_chunks

def create_flat_index(embeddings: np.ndarray):
    """
    创建 FAISS Flat 索引（暴力搜索）
    
    Flat 索引是最简单的索引类型，对所有向量进行暴力搜索。
    优点：搜索精度最高，没有近似误差
    缺点：搜索速度慢，适用于小规模数据（<10万条）
    
    使用场景：
    - 数据量较小（<10万条）
    - 对搜索精度要求极高
    - 需要作为基准测试对比其他索引
    """
    
    print("\n" + "=" * 60)
    print("1. 创建 Flat 索引（暴力搜索）")
    print("=" * 60)
    
    dimension = embeddings.shape[1]
    
    index = faiss.IndexFlatL2(dimension)
    
    index.add(embeddings)
    
    print(f"索引创建完成！")
    print(f"向量维度: {dimension}")
    print(f"索引中的向量数量: {index.ntotal}")
    print(f"索引类型: {type(index).__name__}")
    
    return index

def create_ivf_index(embeddings: np.ndarray, nlist: int = 10):
    """
    创建 FAISS IVF 索引（倒排文件索引）
    
    IVF（Inverted File）索引通过聚类将向量分成多个桶，
    搜索时只在相关的桶中查找，大大提高搜索速度。
    
    参数：
    - nlist: 聚类中心数量，通常设置为 sqrt(n)
    
    优点：搜索速度快，适用于中等规模数据
    缺点：需要训练，有一定的近似误差
    
    使用场景：
    - 数据量中等（10万-1000万条）
    - 对搜索速度有要求
    - 可以接受一定的精度损失
    """
    
    print("\n" + "=" * 60)
    print("2. 创建 IVF 索引（倒排文件索引）")
    print("=" * 60)
    
    dimension = embeddings.shape[1]
    
    if nlist > len(embeddings):
        nlist = max(1, len(embeddings) // 2)
        print(f"数据量较少，自动调整聚类中心数量为 {nlist}")
    
    quantizer = faiss.IndexFlatL2(dimension)
    
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
    
    print("正在训练 IVF 索引...")
    index.train(embeddings)
    
    index.add(embeddings)
    
    print(f"索引创建完成！")
    print(f"向量维度: {dimension}")
    print(f"索引中的向量数量: {index.ntotal}")
    print(f"聚类中心数量: {nlist}")
    print(f"索引类型: {type(index).__name__}")
    
    return index

def create_pq_index(embeddings: np.ndarray, nlist: int = 10, m: int = 8):
    """
    创建 FAISS PQ 索引（乘积量化索引）
    
    PQ（Product Quantization）通过将向量分成多个子向量，
    对每个子向量进行量化压缩，大大减少内存占用。
    
    参数：
    - nlist: 聚类中心数量
    - m: 子向量数量，必须能整除向量维度
    
    优点：内存占用小，搜索速度快
    缺点：有较大的近似误差
    
    使用场景：
    - 数据量很大（>1000万条）
    - 内存有限
    - 可以接受较大的精度损失
    """
    
    print("\n" + "=" * 60)
    print("3. 创建 PQ 索引（乘积量化索引）")
    print("=" * 60)
    
    dimension = embeddings.shape[1]
    
    adjusted_m = m
    while dimension % adjusted_m != 0 and adjusted_m > 1:
        adjusted_m -= 1
    
    if adjusted_m != m:
        print(f"维度 {dimension} 不能被 m={m} 整除，自动调整为 m={adjusted_m}")
    
    min_points_needed = nlist * 256
    if len(embeddings) < min_points_needed:
        print(f"警告：训练点数({len(embeddings)}) 少于建议数量({min_points_needed})")
        print("PQ 索引需要较多训练点才能收敛，结果可能不够准确")
        print("实际生产中建议至少使用数万条数据训练 PQ 索引")
    
    try:
        index = faiss.IndexIVFPQ(
            faiss.IndexFlatL2(dimension),
            dimension,
            nlist,
            adjusted_m,
            8
        )
        
        print("正在训练 PQ 索引...")
        index.train(embeddings)
        
        index.add(embeddings)
        
        print(f"索引创建完成！")
        print(f"向量维度: {dimension}")
        print(f"索引中的向量数量: {index.ntotal}")
        print(f"聚类中心数量: {nlist}")
        print(f"子向量数量: {adjusted_m}")
        print(f"索引类型: {type(index).__name__}")
        
        return index
    except Exception as e:
        print(f"PQ 索引创建失败: {e}")
        print("原因：训练数据量不足以训练 PQ 索引（PQ 需要至少 256*m 个训练点）")
        print("在实际应用中，请使用更多数据（建议至少数万条）来训练 PQ 索引")
        print("当前演示中，我们将使用 Flat 索引代替 PQ 索引进行后续步骤")
        return None

def search_index(index, query_vector: np.ndarray, k: int = 3):
    """
    在索引中搜索最相似的向量
    
    参数：
    - index: FAISS 索引对象
    - query_vector: 查询向量
    - k: 返回最相似的 k 个结果
    
    返回：
    - distances: 距离数组（越小越相似）
    - indices: 索引数组（原始数据中的位置）
    """
    
    distances, indices = index.search(query_vector, k)
    
    return distances[0], indices[0]

def search_demo(index, embeddings, chunks, query: str, model):
    """
    演示相似性搜索
    
    将用户查询转换为向量，然后在索引中搜索最相似的文本块
    """
    
    print(f"\n搜索查询: '{query}'")
    
    query_vector = model.encode([query])
    
    distances, indices = search_index(index, query_vector, k=3)
    
    print(f"\n搜索结果（前3个）:")
    print(f"{'排名':<6} {'距离':<10} {'内容'}")
    print("-" * 80)
    
    for i, (dist, idx) in enumerate(zip(distances, indices)):
        similarity = 1 / (1 + dist)
        print(f"{i+1:<6} {dist:<10.4f} {chunks[idx][:60]}...")
    
    return distances, indices

def compare_index_types(embeddings, chunks, model):
    """
    对比不同索引类型的搜索效果
    
    通过搜索相同的查询，对比不同索引的结果和性能
    """
    
    print("\n" + "=" * 60)
    print("4. 不同索引类型对比")
    print("=" * 60)
    
    queries = [
        "什么是 FAISS？",
        "如何进行文本分块？",
        "Embedding 是什么？"
    ]
    
    indices = {}
    indices["Flat"] = create_flat_index(embeddings.copy())
    indices["IVF"] = create_ivf_index(embeddings.copy())
    pq_idx = create_pq_index(embeddings.copy())
    if pq_idx is not None:
        indices["PQ"] = pq_idx
    
    for query in queries:
        print(f"\n查询: '{query}'")
        print(f"{'索引类型':<10} {'结果1距离':<15} {'结果2距离':<15} {'结果3距离':<15}")
        print("-" * 60)
        
        for name, index in indices.items():
            distances, _ = search_index(index, model.encode([query]), k=3)
            print(f"{name:<10} {distances[0]:<15.4f} {distances[1]:<15.4f} {distances[2]:<15.4f}")

def save_and_load_index(index, filename: str):
    """
    保存和加载 FAISS 索引
    
    FAISS 索引可以序列化到磁盘，方便下次使用
    """
    
    print("\n" + "=" * 60)
    print("5. 索引保存与加载")
    print("=" * 60)
    
    faiss.write_index(index, filename)
    print(f"索引已保存到文件: {filename}")
    
    loaded_index = faiss.read_index(filename)
    print(f"索引已从文件加载！")
    print(f"加载的索引类型: {type(loaded_index).__name__}")
    print(f"索引中的向量数量: {loaded_index.ntotal}")
    
    return loaded_index

def explain_faiss_principle():
    """
    解释 FAISS 的工作原理
    
    FAISS（Facebook AI Similarity Search）是 Facebook 开源的向量检索库：
    1. Flat 索引：暴力搜索，精确但慢
    2. IVF 索引：聚类+倒排，快速但有近似误差
    3. PQ 索引：乘积量化，压缩存储，更快但误差更大
    """
    
    print("\n" + "=" * 60)
    print("FAISS 原理说明")
    print("=" * 60)
    print("""
FAISS（Facebook AI Similarity Search）核心原理：

1. 为什么需要向量索引？
   - 直接暴力搜索的时间复杂度是 O(n)
   - 当 n 很大时（如百万级），搜索速度很慢
   - 向量索引通过空间划分或量化，将搜索复杂度降低到 O(log n) 或更低

2. Flat 索引（IndexFlatL2）：
   - 最简单的索引类型，存储所有原始向量
   - 搜索时计算查询向量与所有向量的距离
   - 优点：精度最高，无近似误差
   - 缺点：搜索慢，内存占用大
   - 适用：小规模数据（<10万条）

3. IVF 索引（IndexIVFFlat）：
   - 通过聚类将向量分成多个桶（list）
   - 搜索时先找到最近的几个桶，然后在这些桶内搜索
   - 需要先训练聚类中心
   - 优点：搜索速度快
   - 缺点：有近似误差，需要训练
   - 适用：中等规模数据（10万-1000万条）

4. PQ 索引（IndexIVFPQ）：
   - 将向量分成 m 个子向量
   - 对每个子向量进行量化，用少量比特表示
   - 存储量化后的码本，大大减少内存占用
   - 优点：内存占用小，搜索速度极快
   - 缺点：近似误差较大
   - 适用：大规模数据（>1000万条）

5. 索引选择建议：
   - 数据量 < 10万：使用 Flat 索引
   - 数据量 10万-1000万：使用 IVF 索引
   - 数据量 > 1000万：使用 PQ 索引
   - 根据精度需求和性能要求进行权衡

6. 距离度量：
   - L2 距离：欧氏距离，常用
   - Inner Product：内积，适用于归一化向量
   - Cosine Similarity：余弦相似度（归一化后等价于内积）
""")

if __name__ == "__main__":
    print("=" * 60)
    print("FAISS 向量索引教程")
    print("=" * 60)
    print("\n本教程演示如何使用 FAISS 构建向量索引并进行相似性搜索")
    print("FAISS 是 Facebook 开源的高效向量检索库")
    print("支持多种索引类型，适用于不同规模的数据\n")
    
    print("步骤1：加载 Embedding 模型和示例数据...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunks = load_sample_data()
    
    print(f"示例数据数量: {len(chunks)}")
    
    print("\n步骤2：将文本转换为向量...")
    embeddings = model.encode(chunks)
    print(f"向量形状: {embeddings.shape}")
    
    flat_index = create_flat_index(embeddings)
    
    ivf_index = create_ivf_index(embeddings)
    
    pq_index = create_pq_index(embeddings)
    
    print("\n步骤3：演示相似性搜索...")
    search_demo(flat_index, embeddings, chunks, "什么是 FAISS？", model)
    search_demo(flat_index, embeddings, chunks, "如何进行文本分块？", model)
    
    compare_index_types(embeddings, chunks, model)
    
    save_and_load_index(flat_index, "data/faiss_index.bin")
    
    explain_faiss_principle()
    
    print("\n" + "=" * 60)
    print("FAISS 向量索引教程完成！")
    print("=" * 60)
