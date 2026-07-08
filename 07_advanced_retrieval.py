import os
from dotenv import load_dotenv
from openai import OpenAI
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
)
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.retrievers.bm25 import BM25Retriever
from llama_parse import LlamaParse
import faiss
import numpy as np

class CloudEmbedding:
    """
    云端 Embedding 模型
    
    支持：
    - 百炼平台 (text-embedding-v4)
    
    工作原理：
    通过 API 将文本转换为向量，无需本地下载模型
    """
    
    def __init__(self):
        load_dotenv()
        
        api_key = os.getenv("BaiLian_api")
        base_url = os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.model_name = os.getenv("BAILIAN_EMBEDDING_MODEL", "text-embedding-v4")
        
        if not api_key:
            raise ValueError("未配置 BAILIAN_API")
        
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.dimension = 1024
        print(f"使用百炼 Embedding: {self.model_name}")
    
    def get_query_embedding(self, text):
        """获取查询向量"""
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Embedding API 调用失败: {e}")
            raise
    
    def get_text_embedding(self, text):
        """获取文本向量"""
        return self.get_query_embedding(text)

class CloudReranker:
    """
    云端 Reranker 重排序器
    
    使用百炼平台的 API 进行重排序
    """
    
    def __init__(self):
        load_dotenv()
        
        api_key = os.getenv("BaiLian_api")
        base_url = os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        
        if not api_key:
            raise ValueError("未配置 BAILIAN_API")
        
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = "qwen3.7-plus"
        print(f"使用百炼 Reranker (通过 {self.model_name}): {self.model_name}")
    
    def rerank(self, query, nodes):
        """对检索结果进行重排序"""
        if not nodes:
            return nodes
        
        try:
            documents = [node.text for node in nodes]
            
            doc_list_str = "\n".join([f"{i+1}. {doc[:200]}" for i, doc in enumerate(documents)])
            
            prompt = f"""你是一个专业的文档相关性排序助手。请根据查询与每个文档的相关性打分。

查询: {query}

文档列表:
{doc_list_str}

请只返回相关性分数，用逗号分隔，分数范围0-1，1表示最相关。不要包含任何其他文字。
格式示例: 0.95, 0.78, 0.32"""
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "你是一个专业的文档相关性排序助手。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )
            
            score_str = response.choices[0].message.content.strip()
            
            scores = []
            for s in score_str.split(","):
                try:
                    scores.append(float(s.strip()))
                except ValueError:
                    scores.append(0.0)
            
            if len(scores) < len(nodes):
                scores.extend([0.0] * (len(nodes) - len(scores)))
            
            from llama_index.core.schema import NodeWithScore
            scored_nodes = list(zip(nodes, scores))
            scored_nodes.sort(key=lambda x: x[1], reverse=True)
            
            return [
                NodeWithScore(node=node, score=score)
                for node, score in scored_nodes[:3]
            ]
        
        except Exception as e:
            print(f"云端 Reranker 调用失败: {e}")
            return nodes

def load_documents():
    """加载文档"""
    documents = []
    md_path = "data/sample.md"
    if os.path.exists(md_path):
        md_reader = SimpleDirectoryReader(input_files=[md_path])
        documents.extend(md_reader.load_data())
    
    pdf_path = "data/sample.pdf"
    if os.path.exists(pdf_path):
        load_dotenv()
        api_key = os.getenv("LLAMA_CLOUD_API_KEY")
        if api_key:
            parser = LlamaParse(api_key=api_key, result_type="markdown", verbose=False)
            pdf_docs = parser.load_data(pdf_path)
            documents.extend(pdf_docs)
    
    if not documents:
        raise ValueError("未能加载任何文档")
    
    return documents

def split_documents(documents):
    """文本分块"""
    text_splitter = SentenceSplitter(chunk_size=500, chunk_overlap=50)
    nodes = text_splitter.get_nodes_from_documents(documents)
    return nodes

def setup_llm():
    """配置云端 LLM（百炼平台）"""
    load_dotenv()
    
    api_key = os.getenv("BaiLian_api")
    base_url = os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model_name = os.getenv("BAILIAN_MODEL", "qwen3.7-plus")
    
    if not api_key:
        raise ValueError("未配置 BAILIAN_API")
    
    client = OpenAI(api_key=api_key, base_url=base_url)
    print(f"使用百炼 LLM: {model_name}")
    
    return client, model_name

def build_vector_index(nodes, embed_model, dimension):
    """构建 FAISS 向量索引"""
    faiss_index = faiss.IndexFlatL2(dimension)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    
    for node in nodes:
        embedding = embed_model.get_text_embedding(node.text)
        node.embedding = np.array(embedding)
    
    Settings.embed_model = None
    
    index = VectorStoreIndex(
        nodes,
        vector_store=vector_store,
        embed_model=None,
        show_progress=True,
    )
    return index, faiss_index

class HyDERetriever:
    """
    HyDE (Hypothetical Document Embeddings) 检索器
    
    使用云端 LLM 生成假设文档
    """
    
    def __init__(self, faiss_index, llm_client, model_name, embed_model, nodes):
        self.faiss_index = faiss_index
        self.llm_client = llm_client
        self.model_name = model_name
        self.embed_model = embed_model
        self.node_dict = {node.id_: node for node in nodes}
    
    def generate_hypothetical_document(self, query):
        """生成假设文档"""
        prompt = f"""请根据用户的问题，生成一段详细的假设性回答文档。
这段文档应该包含用户可能想了解的相关信息。

用户问题：{query}

假设文档："""
        
        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "你是一个专业的技术文档编写助手。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content
    
    def retrieve(self, query):
        """执行 HyDE 检索"""
        hypothetical_doc = self.generate_hypothetical_document(query)
        query_embedding = np.array(self.embed_model.get_query_embedding(hypothetical_doc)).astype('float32')
        query_embedding = query_embedding.reshape(1, -1)
        
        distances, indices = self.faiss_index.search(query_embedding, 3)
        
        max_dist = max(distances[0]) if len(distances[0]) > 0 else 1.0
        if max_dist == 0:
            max_dist = 1.0
        
        from llama_index.core.schema import NodeWithScore
        results = []
        for i, idx in enumerate(indices[0]):
            node_id = list(self.node_dict.keys())[idx]
            node = self.node_dict[node_id]
            score = 1.0 - (distances[0][i] / max_dist)
            results.append(NodeWithScore(node=node, score=score))
        
        return results

class MultiQueryRetriever:
    """
    Multi-Query 检索器
    
    使用云端 LLM 将查询改写为多个角度
    """
    
    def __init__(self, faiss_index, llm_client, model_name, embed_model, nodes, num_queries=3):
        self.faiss_index = faiss_index
        self.llm_client = llm_client
        self.model_name = model_name
        self.embed_model = embed_model
        self.num_queries = num_queries
        self.node_dict = {node.id_: node for node in nodes}
    
    def generate_queries(self, query):
        """生成多个查询变体"""
        prompt = f"""请将以下用户查询改写为 {self.num_queries} 个不同角度的查询，每个查询从不同侧重点表达同一个问题。

用户查询：{query}

改写后的查询（每行一个）："""
        
        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "你是一个专业的查询改写助手。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
        )
        queries = [q.strip() for q in response.choices[0].message.content.split("\n") if q.strip()]
        return queries[:self.num_queries]
    
    def _search(self, query_text):
        """执行向量检索"""
        query_embedding = np.array(self.embed_model.get_query_embedding(query_text)).astype('float32')
        query_embedding = query_embedding.reshape(1, -1)
        
        distances, indices = self.faiss_index.search(query_embedding, 3)
        
        max_dist = max(distances[0]) if len(distances[0]) > 0 else 1.0
        if max_dist == 0:
            max_dist = 1.0
        
        from llama_index.core.schema import NodeWithScore
        results = []
        for i, idx in enumerate(indices[0]):
            node_id = list(self.node_dict.keys())[idx]
            node = self.node_dict[node_id]
            score = 1.0 - (distances[0][i] / max_dist)
            results.append(NodeWithScore(node=node, score=score))
        
        return results
    
    def retrieve(self, query):
        """执行 Multi-Query 检索"""
        queries = self.generate_queries(query)
        
        all_nodes = {}
        for q in queries:
            nodes = self._search(q)
            for node in nodes:
                node_id = node.node.id_
                if node_id not in all_nodes or node.score > all_nodes[node_id].score:
                    all_nodes[node_id] = node
        
        sorted_nodes = sorted(all_nodes.values(), key=lambda x: x.score, reverse=True)
        return sorted_nodes[:3]

class HybridRetriever:
    """
    BM25 + Embedding 混合检索器
    """
    
    def __init__(self, faiss_index, nodes, embed_model, embedding_weight=0.6, bm25_weight=0.4):
        self.faiss_index = faiss_index
        self.bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)
        self.embed_model = embed_model
        self.embedding_weight = embedding_weight
        self.bm25_weight = bm25_weight
        self.node_dict = {node.id_: node for node in nodes}
    
    def _embedding_search(self, query_text):
        """执行向量检索"""
        query_embedding = np.array(self.embed_model.get_query_embedding(query_text)).astype('float32')
        query_embedding = query_embedding.reshape(1, -1)
        
        distances, indices = self.faiss_index.search(query_embedding, 5)
        
        max_dist = max(distances[0]) if len(distances[0]) > 0 else 1.0
        if max_dist == 0:
            max_dist = 1.0
        
        from llama_index.core.schema import NodeWithScore
        results = []
        for i, idx in enumerate(indices[0]):
            node_id = list(self.node_dict.keys())[idx]
            node = self.node_dict[node_id]
            score = 1.0 - (distances[0][i] / max_dist)
            results.append(NodeWithScore(node=node, score=score))
        
        return results
    
    def retrieve(self, query):
        """执行混合检索"""
        embedding_nodes = self._embedding_search(query)
        bm25_nodes = self.bm25_retriever.retrieve(query)
        
        all_nodes = {}
        
        for node in embedding_nodes:
            node_id = node.node.id_
            all_nodes[node_id] = {
                'node': node.node,
                'score': node.score * self.embedding_weight,
            }
        
        for node in bm25_nodes:
            node_id = node.node.id_
            if node_id in all_nodes:
                all_nodes[node_id]['score'] += node.score * self.bm25_weight
            else:
                all_nodes[node_id] = {
                    'node': node.node,
                    'score': node.score * self.bm25_weight,
                }
        
        sorted_results = sorted(
            all_nodes.values(),
            key=lambda x: x['score'],
            reverse=True
        )
        
        from llama_index.core.schema import NodeWithScore
        return [
            NodeWithScore(node=r['node'], score=r['score'])
            for r in sorted_results[:3]
        ]

def generate_answer(llm_client, model_name, query, source_nodes):
    """生成回答"""
    context_parts = []
    for i, node in enumerate(source_nodes):
        context_parts.append(f"【来源 {i+1}】\n{node.text}")
    
    context = "\n\n".join(context_parts)
    
    prompt = f"""请根据以下上下文回答用户的问题。如果上下文中没有相关信息，请回答"根据现有资料无法回答"。
回答时请引用相关来源编号。

【上下文】
{context}

【用户问题】
{query}

【回答】"""
    
    if hasattr(llm_client, 'chat'):
        response = llm_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "你是一个专业的知识问答助手，擅长根据提供的上下文准确回答问题。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content
    else:
        response = llm_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "你是一个专业的知识问答助手，擅长根据提供的上下文准确回答问题。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content

def run_query_with_retriever(retriever, query, retriever_name):
    """使用指定检索器执行查询"""
    print(f"\n{'='*60}")
    print(f"检索策略: {retriever_name}")
    print(f"{'='*60}")
    print(f"\n查询: '{query}'")
    
    nodes = retriever.retrieve(query)
    
    print(f"\n检索结果:")
    for i, node in enumerate(nodes):
        print(f"\n--- 结果 {i+1} (分数: {node.score:.4f}) ---")
        print(f"内容预览: {node.text[:150]}...")
    
    return nodes

def run_advanced_retrieval_demo():
    """高级检索策略演示"""
    print("="*60)
    print("RAG 高级检索策略教程（云端 API）")
    print("="*60)
    print("""
本教程使用百炼平台云端 API 实现 RAG 高级检索策略：

1. HyDE (Hypothetical Document Embeddings)
   - 使用百炼 LLM 生成假设文档
   - 适合概念性、抽象问题

2. Multi-Query
   - 使用百炼 LLM 将查询改写为多个角度
   - 提高召回率，减少漏检

3. BM25 + Embedding 混合检索
   - BM25 精确关键词匹配
   - 百炼 Embedding API 语义理解

4. Cloud Reranker 重排序
   - 使用百炼 Reranker API 重排序
   - 提高最终结果质量

使用的云端服务：
- Embedding: 百炼 text-embedding-v4
- Reranker: 百炼 qwen-plus
- LLM: 百炼 qwen-plus
""")
    
    print("\n[步骤1] 加载文档...")
    documents = load_documents()
    print(f"✓ 加载文档完成，共 {len(documents)} 个文档")
    
    print("\n[步骤2] 文本分块...")
    nodes = split_documents(documents)
    print(f"✓ 文本分块完成，共 {len(nodes)} 个节点")
    
    print("\n[步骤3] 配置云端 Embedding（百炼）...")
    embed_model = CloudEmbedding()
    print(f"✓ Embedding 配置完成，模型: {embed_model.model_name}, 维度: {embed_model.dimension}")
    
    print("\n[步骤4] 配置云端 LLM（百炼）...")
    llm_client, model_name = setup_llm()
    print(f"✓ LLM 配置完成，模型: {model_name}")
    
    print("\n[步骤5] 构建向量索引...")
    index, faiss_index = build_vector_index(nodes, embed_model, embed_model.dimension)
    print("✓ 向量索引构建完成")
    
    print("\n" + "="*60)
    print("[步骤6] 创建各种检索器")
    print("="*60)
    
    print("\n创建 HyDE 检索器...")
    hyde_retriever = HyDERetriever(faiss_index, llm_client, model_name, embed_model, nodes)
    print("✓ HyDE 检索器创建完成")
    
    print("\n创建 Multi-Query 检索器...")
    multi_query_retriever = MultiQueryRetriever(faiss_index, llm_client, model_name, embed_model, nodes)
    print("✓ Multi-Query 检索器创建完成")
    
    print("\n创建 BM25+Embedding 混合检索器...")
    hybrid_retriever = HybridRetriever(faiss_index, nodes, embed_model)
    print("✓ 混合检索器创建完成（权重: Embedding=0.6, BM25=0.4）")
    
    print("\n创建云端 Reranker（百炼）...")
    use_reranker = False
    reranker = None
    
    try:
        reranker = CloudReranker()
        use_reranker = True
        print("✓ 云端 Reranker 创建完成（百炼）")
    except Exception as e:
        print(f"✗ 百炼 Reranker 创建失败: {e}")
        print("将使用混合检索结果直接生成回答")
    
    print("\n" + "="*60)
    print("[步骤7] 执行查询对比测试")
    print("="*60)
    
    queries = [
        "什么是 RAG？",
        "常用的向量数据库有哪些？",
    ]
    
    for query in queries:
        print("\n" + "-"*60)
        print(f"测试查询: '{query}'")
        print("-"*60)
        
        print("\n【1. 基础向量检索】")
        query_embedding = np.array(embed_model.get_query_embedding(query)).astype('float32')
        query_embedding = query_embedding.reshape(1, -1)
        distances, indices = faiss_index.search(query_embedding, 3)
        
        max_dist = max(distances[0]) if len(distances[0]) > 0 else 1.0
        if max_dist == 0:
            max_dist = 1.0
        
        from llama_index.core.schema import NodeWithScore
        node_dict = {node.id_: node for node in nodes}
        basic_nodes = []
        for i, idx in enumerate(indices[0]):
            node_id = list(node_dict.keys())[idx]
            node = node_dict[node_id]
            score = 1.0 - (distances[0][i] / max_dist)
            basic_nodes.append(NodeWithScore(node=node, score=score))
        
        print(f"\n查询: '{query}'")
        print(f"\n检索结果:")
        for i, node in enumerate(basic_nodes):
            print(f"\n--- 结果 {i+1} (分数: {node.score:.4f}) ---")
            print(f"内容预览: {node.text[:150]}...")
        
        print("\n【2. HyDE 检索】")
        print("(正在生成假设文档...)")
        hyde_nodes = run_query_with_retriever(hyde_retriever, query, "HyDE")
        
        print("\n【3. Multi-Query 检索】")
        print("(正在生成多个查询变体...)")
        mq_nodes = run_query_with_retriever(multi_query_retriever, query, "Multi-Query")
        
        print("\n【4. 混合检索 (BM25+Embedding)】")
        hybrid_nodes = run_query_with_retriever(hybrid_retriever, query, "混合检索")
        
        if use_reranker:
            print("\n【5. 混合检索 + 云端 Reranker】")
            reranked_nodes = reranker.rerank(query, [n.node for n in hybrid_nodes])
            print(f"\n重排序结果:")
            for i, node in enumerate(reranked_nodes):
                print(f"\n--- 结果 {i+1} (重排序分数: {node.score:.4f}) ---")
                print(f"内容预览: {node.text[:150]}...")
            
            final_nodes = reranked_nodes
        else:
            final_nodes = hybrid_nodes
        
        print(f"\n【最终回答】")
        answer = generate_answer(llm_client, model_name, query, [n.node for n in final_nodes])
        print(f"回答: {answer}")

def explain_advanced_strategies():
    """解释高级检索策略"""
    print("\n" + "="*60)
    print("高级检索策略详解（云端 API 版）")
    print("="*60)
    print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│                     云端 API 检索策略对比                                   │
├──────────────┬──────────────────────────────────────────────┬──────────────┤
│   策略名称   │                     原理                      │    云端服务   │
├──────────────┼──────────────────────────────────────────────┼──────────────┤
│   HyDE       │ 生成假设文档 → 向量化 → 搜索                 │ 百炼 LLM     │
│              │ 填补查询与文档的语义差距                     │              │
├──────────────┼──────────────────────────────────────────────┼──────────────┤
│ Multi-Query │ 查询改写为多个角度 → 分别检索 → 合并去重      │ 百炼 LLM     │
│              │ 提高召回率，减少漏检                         │              │
├──────────────┼──────────────────────────────────────────────┼──────────────┤
│ 混合检索    │ BM25关键词匹配 + 云端Embedding语义理解        │ 百炼 Embedding│
│              │ 权重可调，平衡精确率和召回率                 │              │
├──────────────┼──────────────────────────────────────────────┼──────────────┤
│  Reranker   │ 检索获取候选 → 云端重排序                    │ 百炼 LLM     │
│              │ 理解深层语义关系，提升最终结果质量           │              │
└──────────────┴──────────────────────────────────────────────┴──────────────┘

云端服务配置：

百炼平台 (Bailian):
  - API Key: BAILIAN_API (系统环境变量)
  - Base URL: BAILIAN_BASE_URL (默认: https://dashscope.aliyuncs.com/compatible-mode/v1)
  - LLM 模型: qwen-plus
  - Embedding 模型: text-embedding-v4
  - Reranker 模型: qwen-plus (通过 LLM 打分)

优势：
  ✓ 无需本地下载模型，节省存储空间
  ✓ 模型自动更新，始终使用最新版本
  ✓ 云端计算，无需本地 GPU/CPU 资源
  ✓ API 调用方便，无需维护模型环境
""")

if __name__ == "__main__":
    run_advanced_retrieval_demo()
    explain_advanced_strategies()
    
    print("\n" + "="*60)
    print("高级检索策略教程完成！")
    print("="*60)
