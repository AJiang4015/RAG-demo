from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def create_pdf():
    c = canvas.Canvas("data/sample.pdf", pagesize=letter)
    width, height = letter
    
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Introduction to RAG")
    
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, "What is RAG?")
    
    c.setFont("Helvetica", 10)
    text = ("RAG (Retrieval-Augmented Generation) is a technique that combines "
            "information retrieval with generative models. It retrieves relevant "
            "information from external knowledge bases before generating answers, "
            "enhancing the model's knowledge capabilities.")
    c.drawString(50, height - 100, text)
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 130, "Key Components of RAG")
    
    components = [
        "1. Document Loading: Parse documents in various formats (PDF, MD, HTML)",
        "2. Text Splitting: Divide long documents into smaller chunks",
        "3. Embedding: Convert text chunks into numerical vectors",
        "4. Vector Indexing: Store vectors in a vector database",
        "5. Retrieval: Search for similar vectors based on user query",
        "6. Generation: Generate answers using retrieved context"
    ]
    
    y = height - 150
    for component in components:
        c.setFont("Helvetica", 10)
        c.drawString(50, y, component)
        y -= 20
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y - 20, "Benefits of RAG")
    
    benefits = [
        "- Knowledge Updating: Update knowledge base without retraining",
        "- Accuracy: Reduce hallucinations with reliable sources",
        "- Traceability: Track answer sources",
        "- Domain Adaptation: Specialized knowledge Q&A"
    ]
    
    y -= 40
    for benefit in benefits:
        c.setFont("Helvetica", 10)
        c.drawString(50, y, benefit)
        y -= 18
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y - 20, "Common Tools")
    
    tools = [
        "Document Parsing: LlamaParse, PyPDF2",
        "Text Splitting: LangChain, LlamaIndex",
        "Embedding: sentence-transformers, OpenAI",
        "Vector DB: FAISS, Chroma, Milvus"
    ]
    
    y -= 40
    for tool in tools:
        c.setFont("Helvetica", 10)
        c.drawString(50, y, tool)
        y -= 18
    
    c.save()

if __name__ == "__main__":
    create_pdf()
    print("PDF file created: data/sample.pdf")
