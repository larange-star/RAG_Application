from langchain_community.document_loaders import PyPDFLoader,Docx2txtLoader,JSONLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool
from dotenv import load_dotenv
load_dotenv()

@tool
def implenetaion(path_file,query):
    """"
    This tool split the load document only that are pdf,docx,json and txt files then split that document then converted into 
    embedding and then retrieve queried from document
    """
    try:
        if path_file.split('.')[-1]=='pdf':
            doc=PyPDFLoader(file_path=path_file).load()
        elif path_file.split('.')[-1]=='docx':
            doc=Docx2txtLoader(file_path=path_file).load()
        elif path_file.split('.')[-1]=='json':
            doc=JSONLoader(file_path=path_file,jq_schema=".text").load()
        elif path_file.split('.')[-1]=='txt':
            doc=TextLoader(file_path=path_file).load()
        else:
            return 'File extension not found!'
    except:
        raise(FileNotFoundError)
    embed_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    splitter=RecursiveCharacterTextSplitter(chunk_size=400,chunk_overlap=30)
    document_splitted=splitter.split_documents(doc)
    embedding=FAISS.from_documents(documents=document_splitted,embedding=embed_model)
    retriver=embedding.as_retriever(similarity='mmr',searc_kwargs={'k':4})
    result=retriver.invoke(query)
    return result