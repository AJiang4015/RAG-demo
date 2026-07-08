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
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_parse import LlamaParse
import faiss

QWEN_CONTEXT_WINDOWS = {
    "qwen-turbo": 8000,
    "qwen-plus": 131072,
    "qwen-max": 8000,
    "qwen-long": 10000000,
    "qwen2.5-72b-instruct": 131072,
    "qwen2.5-14b-instruct": 131072,
    "qwen2.5-7b-instruct": 131072,
    "qwen2-72b-instruct": 131072,
    "qwen2-57b-a14b-instruct": 32768,
    "qwen2-14b-instruct": 131072,
    "qwen2-7b-instruct": 131072,
}

def load_documents():
    """步骤1：加载文档（PDF + Markdown）"""
    
    print("\n" + "=" * 60)
    print("步骤1：加载文档")
    print("=" * 60)
    
    documents = []
    
    md_path = "data/sample.md"
    if os.path.exists(md_path):
        print(f"正在加载 Markdown 文件: {md_path}")
        md_reader = SimpleDirectoryReader(input_files=[md_path])
        documents.extend(md_reader.load_data())
        print(f"成功加载 {len(documents)} 个 Markdown 文档")
    
    pdf_path = "data/sample.pdf"
    if os.path.exists(pdf_path):
        load_dotenv()
        api_key = os.getenv("LLAMA_CLOUD_API_KEY")
        
        if api_key:
            print(f"\n正在使用 LlamaParse 加载 PDF 文件: {pdf_path}")
            parser = LlamaParse(
                api_key=api_key,
                result_type="markdown",
                verbose=False,
            )
            pdf_docs = parser.load_data(pdf_path)
            documents.extend(pdf_docs)
            print(f"成功加载 {len(pdf_docs)} 个 PDF 文档片段")
        else:
            print(f"\n跳过 PDF 加载（未配置 LLAMA_CLOUD_API_KEY）")
            print("请在 .env 文件中添加 API Key，或使用 PyPDF2 等本地库")
    
    if not documents:
        raise ValueError("未能加载任何文档")
    
    print(f"\n总计加载 {len(documents)} 个文档")
    
    return documents

def split_documents(documents):
    """步骤2：文本分块"""
    
    print("\n" + "=" * 60)
    print("步骤2：文本分块")
    print("=" * 60)
    
    text_splitter = SentenceSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    
    nodes = text_splitter.get_nodes_from_documents(documents)
    
    print(f"分块完成！原始文档: {len(documents)} 个")
    print(f"分块后节点: {len(nodes)} 个")
    
    total_chars = sum(len(node.text) for node in nodes)
    avg_chars = total_chars // len(nodes) if nodes else 0
    print(f"平均每个块长度: {avg_chars} 字符")
    
    return nodes

def setup_embedding():
    """步骤3：配置 Embedding 模型"""
    
    print("\n" + "=" * 60)
    print("步骤3：配置 Embedding 模型")
    print("=" * 60)
    
    embed_model = HuggingFaceEmbedding(model_name="all-MiniLM-L6-v2")
    
    Settings.embed_model = embed_model
    
    dimension = len(embed_model.get_query_embedding("test"))
    
    print(f"Embedding 模型: all-MiniLM-L6-v2")
    print(f"向量维度: {dimension}")
    
    return embed_model, dimension

def setup_llm():
    """步骤3.5：配置百炼平台 LLM（通过 OpenAI 兼容 SDK 直接调用）"""
    
    print("\n" + "=" * 60)
    print("步骤3.5：配置 LLM 模型")
    print("=" * 60)
    
    load_dotenv()
    api_key = os.getenv("BAILIAN_API")
    base_url = os.getenv("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model_name = os.getenv("BAILIAN_MODEL", "qwen-plus")
    
    if not api_key:
        raise ValueError(
            "未配置 BAILIAN_API，请在 .env 文件中添加：\n"
            "BAILIAN_API=your_api_key_here\n"
            f"可选配置：BAILIAN_BASE_URL（默认: {base_url}）\n"
            f"可选配置：BAILIAN_MODEL（默认: {model_name}）"
        )
    
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    
    context_window = QWEN_CONTEXT_WINDOWS.get(model_name, 131072)
    
    print(f"LLM 配置成功！")
    print(f"模型: {model_name}")
    print(f"上下文窗口: {context_window}")
    print(f"API 地址: {base_url}")
    
    return client, model_name

def build_vector_index(nodes, dimension):
    """步骤4：构建 FAISS 向量索引"""
    
    print("\n" + "=" * 60)
    print("步骤4：构建向量索引")
    print("=" * 60)
    
    faiss_index = faiss.IndexFlatL2(dimension)
    
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    
    index = VectorStoreIndex(
        nodes,
        vector_store=vector_store,
        show_progress=True,
    )
    
    print(f"向量索引构建完成！")
    print(f"索引中的节点数量: {len(index.docstore.docs)}")
    
    return index, faiss_index

def setup_retriever(index):
    """步骤5：配置向量检索器"""
    
    print("\n" + "=" * 60)
    print("步骤5：配置检索器")
    print("=" * 60)
    
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=3,
    )
    
    print("检索器配置完成！")
    print(f"检索器类型: {type(retriever).__name__}")
    print(f"返回结果数量: 3")
    
    return retriever

def generate_answer(llm_client, model_name, query, source_nodes):
    """
    步骤6：使用 LLM 生成回答（RAG 生成阶段）
    
    将检索到的文本块作为上下文，与用户查询一起发送给 LLM
    """
    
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
    
    response = llm_client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "你是一个专业的知识问答助手，擅长根据提供的上下文准确回答问题。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    
    return response.choices[0].message.content

def run_rag_query(retriever, llm_client, model_name, query: str):
    """执行完整 RAG 查询（检索 + 生成）"""
    
    print(f"\n查询: '{query}'")
    
    source_nodes = retriever.retrieve(query)
    
    print(f"\n检索到 {len(source_nodes)} 个相关文本块:")
    for i, node in enumerate(source_nodes):
        print(f"\n--- 结果 {i+1} (相似度分数: {node.score:.4f}) ---")
        print(f"内容预览: {node.text[:150]}...")
    
    print(f"\n正在生成回答...")
    
    answer = generate_answer(llm_client, model_name, query, source_nodes)
    
    print(f"\n回答:")
    print(answer)
    
    return answer, source_nodes

def rag_workflow_demo():
    """完整 RAG 流程演示"""
    
    print("=" * 60)
    print("完整 RAG 流程教程")
    print("=" * 60)
    print("\n本教程演示完整的 RAG（检索增强生成）流程")
    print("流程: 文档加载 → 文本分块 → Embedding → LLM → 向量索引 → 检索 → 生成\n")
    
    documents = load_documents()
    
    nodes = split_documents(documents)
    
    embed_model, dimension = setup_embedding()
    
    llm_client, model_name = setup_llm()
    
    index, faiss_index = build_vector_index(nodes, dimension)
    
    retriever = setup_retriever(index)
    
    print("\n" + "=" * 60)
    print("步骤6：执行 RAG 查询（检索 + 生成）")
    print("=" * 60)
    
    queries = [
        "什么是 RAG？",
        "RAG 的主要步骤有哪些？",
        "常用的向量数据库有哪些？",
        "Embedding 是什么？"
    ]
    
    for query in queries:
        print("\n" + "-" * 60)
        run_rag_query(retriever, llm_client, model_name, query)
    
    return retriever, llm_client, model_name

def explain_rag_workflow():
    """解释 RAG 的完整工作流程"""
    
    print("\n" + "=" * 60)
    print("RAG 工作流程详解")
    print("=" * 60)
    print("""
RAG（Retrieval-Augmented Generation）完整流程：

┌─────────────────────────────────────────────────────────────────┐
│                        用户查询                                 │
│                         "什么是 RAG？"                           │
└──────────────────────┬──────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│ 步骤1：文档加载（Document Loading）                              │
│  - 从本地文件、数据库、API 等来源加载文档                         │
│  - 支持 PDF、Markdown、DOCX、HTML 等多种格式                      │
│  - 示例工具：LlamaParse、PyPDF2、SimpleDirectoryReader           │
└──────────────────────┬──────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│ 步骤2：文本分块（Text Splitting）                                │
│  - 将长文档分割成适合处理的小块（Chunk）                          │
│  - 常用策略：句子分块（SentenceSplitter）、递归分块                │
│  - 参数：chunk_size（块大小）、chunk_overlap（重叠度）            │
│  - 目的：适应 Embedding 模型和 LLM 的上下文窗口限制               │
└──────────────────────┬──────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│ 步骤3：Embedding（向量化）                                       │
│  - 使用预训练模型将文本块转换为数值向量                           │
│  - 常用模型：sentence-transformers（all-MiniLM-L6-v2）           │
│  - 向量维度：通常 384、768、1024 等                              │
│  - 语义相似的文本在向量空间中距离较近                             │
└──────────────────────┬──────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│ 步骤4：向量索引（Vector Indexing）                               │
│  - 将向量存储到向量数据库中                                      │
│  - 构建索引以加速相似性搜索                                      │
│  - 常用向量数据库：FAISS、Chroma、Milvus、Pinecone               │
│  - 索引类型：Flat（暴力搜索）、IVF（倒排）、PQ（乘积量化）        │
└──────────────────────┬──────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│ 步骤5：检索（Retrieval）                                         │
│  - 将用户查询转换为向量                                          │
│  - 在向量数据库中搜索最相似的文本块                              │
│  - 返回 Top-K 个相关结果                                         │
│  - 常用检索策略：语义检索、混合检索                               │
└──────────────────────┬──────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│ 步骤6：生成（Generation）                                        │
│  - 将检索到的上下文与用户查询一起输入到 LLM                       │
│  - LLM 根据上下文生成准确的回答                                  │
│  - 提示词模板：                                                  │
│    "请根据以下上下文回答问题：\n{context}\n\n问题：{query}"       │
│  - 直接调用 OpenAI 兼容 API（百炼平台）                          │
└──────────────────────┬──────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                        最终回答                                 │
│                 "RAG 是检索增强生成技术..."                       │
└─────────────────────────────────────────────────────────────────┘

RAG 的核心价值：
1. 知识更新：无需重新训练模型，只需更新知识库
2. 准确性：减少模型幻觉，提供可靠的信息来源
3. 可追溯性：可以追踪回答的来源
4. 领域适配：适用于特定领域的专业知识问答
""")

if __name__ == "__main__":
    retriever, llm_client, model_name = rag_workflow_demo()
    
    explain_rag_workflow()
    
    print("\n" + "=" * 60)
    print("完整 RAG 流程教程完成！")
    print("=" * 60)
    print("\n你已经完成了 RAG 技术的完整学习流程：")
    print("1. 文档加载（01_load_pdf.py, 02_load_md.py）")
    print("2. 文本分块（03_text_splitting.py）")
    print("3. Embedding（04_embedding_basics.py）")
    print("4. 向量索引（05_faiss_index.py）")
    print("5. 完整 RAG 流程（06_rag_end_to_end.py）")
    print("\n建议按顺序运行每个脚本，深入理解每个步骤！")
