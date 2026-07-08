from sentence_transformers import SentenceTransformer, util
import numpy as np

def load_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """
    加载预训练的 Embedding 模型
    
    sentence-transformers 提供了多种预训练模型：
    - all-MiniLM-L6-v2: 轻量级模型，速度快，适用于大多数场景
    - all-mpnet-base-v2: 性能更好，但模型更大
    - paraphrase-multilingual-MiniLM-L12-v2: 多语言支持
    
    Embedding 的原理：
    1. 将文本输入预训练的 Transformer 模型
    2. 模型输出文本的语义向量表示
    3. 语义相似的文本在向量空间中距离较近
    """
    
    print(f"正在加载 Embedding 模型: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"模型加载完成！向量维度: {model.get_sentence_embedding_dimension()}")
    
    return model

def text_to_vector(model, text: str):
    """
    将文本转换为向量
    
    Embedding 过程：
    1. 文本经过 Tokenizer 转换为 token
    2. Transformer 模型处理 token 序列
    3. 使用 <[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> 或特殊 token 的输出作为向量表示
    """
    
    vector = model.encode(text)
    return vector

def compute_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    计算两个向量的余弦相似度
    
    余弦相似度范围：[-1, 1]
    - 1: 完全相同
    - 0: 正交（无相关性）
    - -1: 完全相反
    
    公式：similarity = (vec1 · vec2) / (||vec1|| × ||vec2||)
    """
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)

def similarity_demo(model):
    """
    演示语义相似度
    
    通过对比相似和不相似文本的向量距离，理解 Embedding 的语义映射能力
    """
    
    print("\n" + "=" * 60)
    print("语义相似度演示")
    print("=" * 60)
    
    sentences = [
        "RAG 是检索增强生成技术",
        "检索增强生成是 RAG 的全称",
        "猫喜欢吃鱼",
        "狗喜欢啃骨头",
        "深度学习是机器学习的分支",
        "机器学习是人工智能的分支"
    ]
    
    embeddings = model.encode(sentences)
    
    print("\n向量维度:", embeddings.shape)
    
    print("\n相似度矩阵（余弦相似度）:")
    print(f"{'句子':<30} {'RAG技术':<10} {'猫吃鱼':<10} {'深度学习':<10}")
    print("-" * 70)
    
    for i, sentence in enumerate(sentences):
        sim_rag = compute_cosine_similarity(embeddings[i], embeddings[0])
        sim_cat = compute_cosine_similarity(embeddings[i], embeddings[2])
        sim_dl = compute_cosine_similarity(embeddings[i], embeddings[4])
        
        print(f"{sentence[:28]:<30} {sim_rag:<10.4f} {sim_cat:<10.4f} {sim_dl:<10.4f}")
    
    print("\n分析：")
    print("1. 'RAG 是检索增强生成技术' 和 '检索增强生成是 RAG 的全称' 相似度很高（语义相同）")
    print("2. '猫喜欢吃鱼' 和 '狗喜欢啃骨头' 有一定相似度（都是动物习性）")
    print("3. '深度学习' 和 '机器学习' 相似度较高（技术概念相关）")
    print("4. RAG 相关句子与猫/狗句子相似度很低（语义无关）")

def vector_properties_demo(model):
    """
    演示向量的数学性质
    
    Embedding 向量具有以下性质：
    1. 语义相似的文本向量距离近
    2. 向量的方向表示语义
    3. 向量的长度表示信息丰富度
    """
    
    print("\n" + "=" * 60)
    print("向量性质演示")
    print("=" * 60)
    
    sentences = [
        "苹果是一种水果",
        "苹果公司生产手机",
        "香蕉是一种水果",
        "华为公司生产手机"
    ]
    
    embeddings = model.encode(sentences)
    
    print("\n向量长度对比：")
    for i, sentence in enumerate(sentences):
        norm = np.linalg.norm(embeddings[i])
        print(f"{sentence}: 长度 = {norm:.4f}")
    
    print("\n水果类相似度：")
    fruit_sim = compute_cosine_similarity(embeddings[0], embeddings[2])
    print(f"'苹果是一种水果' 与 '香蕉是一种水果': {fruit_sim:.4f}")
    
    print("\n公司类相似度：")
    company_sim = compute_cosine_similarity(embeddings[1], embeddings[3])
    print(f"'苹果公司生产手机' 与 '华为公司生产手机': {company_sim:.4f}")
    
    print("\n跨类别相似度：")
    cross_sim = compute_cosine_similarity(embeddings[0], embeddings[1])
    print(f"'苹果是一种水果' 与 '苹果公司生产手机': {cross_sim:.4f}")

def batch_embedding_demo(model):
    """
    批量文本向量化演示
    
    实际应用中，通常将分块后的文本批量转换为向量
    """
    
    print("\n" + "=" * 60)
    print("批量向量化演示")
    print("=" * 60)
    
    chunks = [
        "RAG（Retrieval-Augmented Generation）是一种将信息检索与生成模型相结合的技术。",
        "文档加载是 RAG 的第一步，需要将各种格式的文档转换为文本。",
        "文本分块是 RAG 的关键步骤，将长文档分割成适合处理的小块。",
        "Embedding 将文本转换为向量，使计算机能够理解文本的语义。",
        "向量索引用于存储和检索向量，常用的有 FAISS、Chroma、Milvus 等。"
    ]
    
    print(f"批量处理 {len(chunks)} 个文本块...")
    
    embeddings = model.encode(chunks)
    
    print(f"\n批量向量化完成！")
    print(f"向量形状: {embeddings.shape}")
    print(f"第一个向量的前10个值: {embeddings[0][:10]}")
    
    return embeddings

def explain_embedding_principle():
    """
    解释 Embedding 的原理
    
    Embedding 是自然语言处理中的核心技术：
    1. 词嵌入（Word Embedding）: 将单词转换为向量
    2. 句子嵌入（Sentence Embedding）: 将句子/段落转换为向量
    3. 文档嵌入（Document Embedding）: 将整个文档转换为向量
    
    训练目标：使语义相似的文本在向量空间中距离较近
    """
    
    print("\n" + "=" * 60)
    print("Embedding 原理说明")
    print("=" * 60)
    print("""
Embedding 的核心思想：将文本映射到高维向量空间

1. 为什么需要 Embedding？
   - 计算机无法直接理解文本，需要将其转换为数值
   - 向量可以表示文本的语义信息
   - 向量空间中的距离可以衡量文本的语义相似度

2. Embedding 的训练方法：
   - 对比学习（Contrastive Learning）
   - 使相似文本的向量靠近，不相似文本的向量远离
   - 常用损失函数：对比损失、三元组损失

3. sentence-transformers 的工作原理：
   - 基于预训练的 Transformer 模型（如 BERT）
   - 添加池化层（Pooling）将序列输出转换为固定长度向量
   - 使用对比学习进行微调

4. 常用模型对比：
   - all-MiniLM-L6-v2: 轻量快速，适合大多数场景
   - all-mpnet-base-v2: 性能更好，模型更大
   - paraphrase-multilingual-*: 多语言支持

5. 向量维度的选择：
   - 维度越高，表达能力越强，但计算和存储成本越高
   - 常见维度：384、768、1024
   - 需要根据具体场景权衡
""")

if __name__ == "__main__":
    print("=" * 60)
    print("Embedding 基础教程")
    print("=" * 60)
    print("\n本教程演示如何使用 sentence-transformers 将文本转换为向量")
    print("Embedding 是 RAG 流程中的关键步骤")
    print("将文本转换为向量后，才能进行相似度检索\n")
    
    model = load_embedding_model()
    
    similarity_demo(model)
    vector_properties_demo(model)
    batch_embedding_demo(model)
    explain_embedding_principle()
    
    print("\n" + "=" * 60)
    print("Embedding 教程完成！")
    print("=" * 60)
