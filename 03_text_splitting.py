from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import (
    SentenceSplitter,
    TokenTextSplitter,
    SemanticSplitterNodeParser,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def load_sample_document():
    """加载示例文档"""
    reader = SimpleDirectoryReader(input_files=["data/sample.md"])
    documents = reader.load_data()
    return documents[0] if documents else None


def sentence_splitter_example(document):
    """
    句子分块器 - SentenceSplitter
    
    llama-index 中最常用的分块器，按句子边界分割文本。
    优点：保持句子完整性，语义连贯
    缺点：块大小可能不均匀
    
    参数：
    - chunk_size: 每个块的最大字符数
    - chunk_overlap: 相邻块之间的重叠字符数
    - separator: 句子分隔符
    """
    
    print("\n" + "=" * 60)
    print("1. SentenceSplitter（句子分块）")
    print("=" * 60)
    print("按句子边界分割，保持语义完整性")
    
    splitter = SentenceSplitter(
        chunk_size=200,
        chunk_overlap=30,
    )
    
    nodes = splitter.get_nodes_from_documents([document])
    
    print(f"\n分块结果：共 {len(nodes)} 个块")
    for i, node in enumerate(nodes[:3]):
        print(f"\n--- 块 {i+1} ---")
        print(f"长度: {len(node.text)} 字符")
        print(f"内容: {node.text[:100]}...")
    
    return nodes


def token_text_splitter_example(document):
    """
    Token 分块器 - TokenTextSplitter
    
    按 token 数量分割文本，更符合 LLM 的处理方式。
    优点：精确控制 token 数量，避免超出模型上下文窗口
    缺点：需要 tokenizer，可能切断句子
    
    参数：
    - chunk_size: 每个块的最大 token 数
    - chunk_overlap: 相邻块之间的重叠 token 数
    - separator: 分隔符
    """
    
    print("\n" + "=" * 60)
    print("2. TokenTextSplitter（Token 分块）")
    print("=" * 60)
    print("按 token 数量分割，更符合 LLM 处理方式")
    
    splitter = TokenTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
    )
    
    nodes = splitter.get_nodes_from_documents([document])
    
    print(f"\n分块结果：共 {len(nodes)} 个块")
    for i, node in enumerate(nodes[:3]):
        print(f"\n--- 块 {i+1} ---")
        print(f"长度: {len(node.text)} 字符")
        print(f"内容: {node.text[:100]}...")
    
    return nodes


def semantic_splitter_example(document):
    """
    语义分块器 - SemanticSplitterNodeParser
    
    基于语义相似度分割文本，在语义变化处分割。
    优点：语义块更自然，保持段落完整性
   缺点：需要 Embedding 模型，速度较慢
    
    参数：
    - embed_model: Embedding 模型
    - buffer_size: 缓冲区大小
    - breakpoint_percentile_threshold: 断点阈值百分位
    """
    
    print("\n" + "=" * 60)
    print("3. SemanticSplitterNodeParser（语义分块）")
    print("=" * 60)
    print("基于语义相似度分割，保持段落完整性")
    
    embed_model = HuggingFaceEmbedding(model_name="all-MiniLM-L6-v2")
    
    splitter = SemanticSplitterNodeParser(
        embed_model=embed_model,
        buffer_size=3,
        breakpoint_percentile_threshold=95,
    )
    
    nodes = splitter.get_nodes_from_documents([document])
    
    print(f"\n分块结果：共 {len(nodes)} 个块")
    for i, node in enumerate(nodes[:3]):
        print(f"\n--- 块 {i+1} ---")
        print(f"长度: {len(node.text)} 字符")
        print(f"内容: {node.text[:100]}...")
    
    return nodes


def langchain_character_splitter_example(document):
    """
    LangChain 字符分块器 - CharacterTextSplitter
    
    最简单的分块方式，按固定字符数分割。
    优点：简单直接，容易理解
    缺点：可能切断句子，语义不完整
    """
    
    print("\n" + "=" * 60)
    print("4. LangChain CharacterTextSplitter（字符分块）")
    print("=" * 60)
    print("按固定字符数分割，最简单的分块方式")
    
    try:
        from langchain_text_splitters import CharacterTextSplitter
        
        text_splitter = CharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=30,
            separator="\n",
        )
        
        chunks = text_splitter.split_text(document.text)
        
        print(f"\n分块结果：共 {len(chunks)} 个块")
        for i, chunk in enumerate(chunks[:3]):
            print(f"\n--- 块 {i+1} ---")
            print(f"长度: {len(chunk)} 字符")
            print(f"内容: {chunk[:100]}...")
        
        return chunks
    except ImportError:
        print("\n未安装 langchain-text-splitters，跳过此示例")
        print("可运行: pip install langchain-text-splitters")
        return []


def langchain_recursive_splitter_example(document):
    """
    LangChain 递归字符分块器 - RecursiveCharacterTextSplitter
    
    最常用的分块器，按多种分隔符递归分割：
    1. 首先尝试按段落分割
    2. 如果段落过大，按句子分割
    3. 如果句子仍过大，按字符分割
    
    优点：综合保持语义完整性的同时控制块大小
    缺点：稍微复杂一些
    """
    
    print("\n" + "=" * 60)
    print("5. LangChain RecursiveCharacterTextSplitter（递归分块）")
    print("=" * 60)
    print("按多种分隔符递归分割，最常用的分块器")
    
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=30,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]
        )
        
        chunks = text_splitter.split_text(document.text)
        
        print(f"\n分块结果：共 {len(chunks)} 个块")
        for i, chunk in enumerate(chunks[:3]):
            print(f"\n--- 块 {i+1} ---")
            print(f"长度: {len(chunk)} 字符")
            print(f"内容: {chunk[:100]}...")
        
        return chunks
    except ImportError:
        print("\n未安装 langchain-text-splitters，跳过此示例")
        print("可运行: pip install langchain-text-splitters")
        return []


def compare_chunk_sizes(document):
    """
    对比不同 chunk_size 的效果
    
    chunk_size 的选择取决于：
    - 模型的上下文窗口大小
    - 文档的复杂度
    - 检索的精度要求
    
    一般建议：
    - 小型模型（<1k token）: 200-500
    - 中型模型（1k-4k token）: 500-1000
    - 大型模型（>4k token）: 1000-2000
    """
    
    print("\n" + "=" * 60)
    print("6. 不同 chunk_size 对比")
    print("=" * 60)
    
    sizes = [100, 200, 500, 1000]
    
    print(f"{'chunk_size':<12} {'块数量':<8} {'平均长度':<10} {'最大长度':<10}")
    print("-" * 50)
    
    for size in sizes:
        splitter = SentenceSplitter(
            chunk_size=size,
            chunk_overlap=int(size * 0.15),
        )
        nodes = splitter.get_nodes_from_documents([document])
        
        lengths = [len(node.text) for node in nodes]
        avg_length = sum(lengths) // len(lengths) if lengths else 0
        max_length = max(lengths) if lengths else 0
        
        print(f"{size:<12} {len(nodes):<8} {avg_length:<10} {max_length:<10}")


def explain_chunk_overlap():
    """
    解释 chunk_overlap 的作用
    
    chunk_overlap 是相邻块之间的重叠部分，用于：
    1. 保持上下文连续性
    2. 避免重要信息被切断在两个块之间
    3. 提高检索的准确性
    
    一般建议设置为 chunk_size 的 10%-20%
    """
    
    print("\n" + "=" * 60)
    print("7. chunk_overlap 作用说明")
    print("=" * 60)
    print("""
chunk_overlap 是相邻块之间的重叠部分：

示例（chunk_size=10, chunk_overlap=3）：
文本: "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

块1: ABCDEFGHIJ
块2: HIJKLMNOPQ
块3: OPQRSTUVWX
块4: VWXYZ

可以看到：
- "HIJ" 在块1和块2之间重叠
- "OPQ" 在块2和块3之间重叠
- "VWX" 在块3和块4之间重叠

作用：
1. 保持上下文连续性：重要信息不会因为分块而丢失
2. 提高检索精度：即使查询跨越两个块，也能被正确检索到
3. 平滑边界：避免在语义边界处切断

建议值：chunk_size 的 10%-20%
""")


if __name__ == "__main__":
    print("=" * 60)
    print("文本分块教程")
    print("=" * 60)
    print("\n本教程演示不同的文本分块策略")
    print("文本分块是 RAG 流程中的关键步骤")
    print("将长文档分割成适合 Embedding 和检索的小块\n")
    
    document = load_sample_document()
    if not document:
        print("错误：无法加载示例文档")
        exit(1)
    
    print(f"原始文档长度: {len(document.text)} 字符")
    print(f"文档预览（前200字符）:")
    print(document.text[:200] + "...\n")
    
    sentence_splitter_example(document)
    token_text_splitter_example(document)
    semantic_splitter_example(document)
    langchain_character_splitter_example(document)
    langchain_recursive_splitter_example(document)
    compare_chunk_sizes(document)
    explain_chunk_overlap()
    
    print("\n" + "=" * 60)
    print("文本分块教程完成！")
    print("=" * 60)
