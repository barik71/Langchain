from langchain_community.document_loaders import PyPDFLoader,PDFPlumberLoader,UnstructuredPDFLoader,OnlinePDFLoader

loader = PyPDFLoader("principal_components.pdf")

docs = loader.load()

print((docs[5].page_content))  # number of pages in the pdf
print(docs[5].metadata)      # metadata of the document