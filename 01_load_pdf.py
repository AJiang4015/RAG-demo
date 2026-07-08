import os
from dotenv import load_dotenv
from llama_parse import LlamaParse

def load_pdf_with_llamaparse(file_path: str) -> str:
    """
    使用 LlamaParse 加载 PDF 文档
    
    LlamaParse 是 llama-index 生态中强大的文档解析工具，
    支持多种格式（PDF、DOCX、PPTX、HTML等），能够保持文档的结构信息。
    
    需要配置 LLAMA_CLOUD_API_KEY 环境变量（注册即可获得免费额度）
    """
    
    load_dotenv()
    
    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise ValueError(
            "未配置 LLAMA_CLOUD_API_KEY 环境变量！\n"
            "请在 .env 文件中添加：LLAMA_CLOUD_API_KEY=your_api_key\n"
            "API Key 可从 https://cloud.llamaindex.ai/ 获取（免费额度可用）"
        )
    
    parser = LlamaParse(
        api_key=api_key,
        result_type="markdown",  
        verbose=True,
    )
    
    print(f"正在解析 PDF 文件: {file_path}")
    documents = parser.load_data(file_path)
    
    if not documents:
        raise ValueError("未能解析到文档内容")
    
    print(f"\n解析完成！共获取到 {len(documents)} 个文档片段")
    
    full_text = ""
    for i, doc in enumerate(documents):
        print(f"\n--- 文档片段 {i+1} ---")
        print(f"元数据: {doc.metadata}")
        print(f"内容预览（前200字符）: {doc.text[:200]}...")
        full_text += doc.text + "\n\n"
    
    print(f"\n完整文本总长度: {len(full_text)} 字符")
    
    return full_text

def load_pdf_fallback(file_path: str) -> str:
    """
    备用方案：使用 PyPDF2 加载 PDF（无需 API Key）
    """
    try:
        from PyPDF2 import PdfReader
        
        reader = PdfReader(file_path)
        full_text = ""
        
        print(f"使用 PyPDF2 解析 PDF，共 {len(reader.pages)} 页")
        
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                full_text += text + "\n\n"
                print(f"第 {page_num+1} 页提取完成，长度: {len(text)} 字符")
        
        print(f"\n完整文本总长度: {len(full_text)} 字符")
        return full_text
    
    except ImportError:
        raise ImportError(
            "需要安装 PyPDF2: pip install PyPDF2\n"
            "或配置 LLAMA_CLOUD_API_KEY 使用 LlamaParse"
        )

if __name__ == "__main__":
    pdf_path = "data/XX-Agent工程师.pdf"
    
    print("=" * 60)
    print("PDF 文档加载教程")
    print("=" * 60)
    print("\n本教程演示如何使用 LlamaParse 加载 PDF 文档")
    print("LlamaParse 是 llama-index 官方提供的文档解析服务")
    print("支持保持文档结构，效果优于传统 PDF 解析库\n")
    
    try:
        text = load_pdf_with_llamaparse(pdf_path)
    except ValueError as e:
        print(f"\n{LlamaParse} 使用失败，尝试备用方案:\n{e}")
        text = load_pdf_fallback(pdf_path)
    
    print("\n" + "=" * 60)
    print("PDF 文档加载完成！")
    print("=" * 60)
