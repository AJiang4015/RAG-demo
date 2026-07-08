from llama_index.core import SimpleDirectoryReader
from pathlib import Path

def load_markdown_file(file_path: str):
    """
    使用 llama-index 的 SimpleDirectoryReader 加载 Markdown 文件
    
    SimpleDirectoryReader 是 llama-index 中最常用的文档加载器，
    支持多种格式（Markdown、TXT、PDF、DOCX等），能够自动识别文件类型。
    
    对于 Markdown 文件，它会保留标题、列表等结构信息。
    """
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    print(f"正在加载 Markdown 文件: {file_path}")
    
    reader = SimpleDirectoryReader(
        input_files=[file_path],
        required_exts=[".md"],
        recursive=False,
    )
    
    documents = reader.load_data()
    
    print(f"\n加载完成！共获取到 {len(documents)} 个文档对象")
    
    full_text = ""
    for i, doc in enumerate(documents):
        print(f"\n--- 文档 {i+1} ---")
        print(f"文件名: {doc.metadata.get('file_name', '未知')}")
        print(f"文件路径: {doc.metadata.get('file_path', '未知')}")
        print(f"文档类型: {doc.metadata.get('document_type', '未知')}")
        print(f"内容预览（前300字符）:")
        print(doc.text[:300] + "..." if len(doc.text) > 300 else doc.text)
        full_text += doc.text + "\n\n"
    
    print(f"\n完整文本总长度: {len(full_text)} 字符")
    
    return documents, full_text

def load_markdown_directory(directory: str):
    """
    批量加载目录中的所有 Markdown 文件
    """
    
    dir_path = Path(directory)
    
    if not dir_path.exists():
        raise FileNotFoundError(f"目录不存在: {dir_path}")
    
    print(f"正在加载目录中的 Markdown 文件: {dir_path}")
    
    reader = SimpleDirectoryReader(
        input_dir=dir_path,
        required_exts=[".md"],
        recursive=True,
    )
    
    documents = reader.load_data()
    
    print(f"\n加载完成！共获取到 {len(documents)} 个 Markdown 文件")
    
    for i, doc in enumerate(documents):
        print(f"\n--- 文件 {i+1} ---")
        print(f"文件名: {doc.metadata.get('file_name', '未知')}")
        print(f"内容长度: {len(doc.text)} 字符")
    
    return documents

def compare_load_methods():
    """
    对比不同文档格式的加载方式
    """
    print("\n" + "=" * 60)
    print("文档加载方式对比")
    print("=" * 60)
    
    comparison = [
        {
            "格式": "PDF",
            "推荐工具": "LlamaParse / PyPDF2 / pdfplumber",
            "特点": "需要解析二进制格式，结构保持较难",
            "API Key": "LlamaParse 需要"
        },
        {
            "格式": "Markdown",
            "推荐工具": "SimpleDirectoryReader / markdown 库",
            "特点": "纯文本格式，结构清晰，易于处理",
            "API Key": "不需要"
        },
        {
            "格式": "DOCX",
            "推荐工具": "LlamaParse / python-docx",
            "特点": "支持复杂格式，表格、图片等",
            "API Key": "LlamaParse 需要"
        },
        {
            "格式": "HTML",
            "推荐工具": "BeautifulSoup / LlamaParse",
            "特点": "需要解析标签，提取正文",
            "API Key": "不需要"
        }
    ]
    
    print(f"{'格式':<10} {'推荐工具':<30} {'特点':<40} {'API Key'}")
    print("-" * 100)
    
    for item in comparison:
        print(f"{item['格式']:<10} {item['推荐工具']:<30} {item['特点']:<40} {item['API Key']}")

if __name__ == "__main__":
    md_path = "data/sample.md"
    
    print("=" * 60)
    print("Markdown 文档加载教程")
    print("=" * 60)
    print("\n本教程演示如何使用 llama-index 加载 Markdown 文档")
    print("SimpleDirectoryReader 是 llama-index 中最常用的文档加载器")
    print("支持自动识别文件类型，保留文档结构\n")
    
    documents, text = load_markdown_file(md_path)
    
    compare_load_methods()
    
    print("\n" + "=" * 60)
    print("Markdown 文档加载完成！")
    print("=" * 60)
