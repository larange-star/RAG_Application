from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader,TextLoader,Docx2txtLoader
from pydantic import BaseModel,Field
from typing import Literal
from langgraph.graph import StateGraph,START,END
from dotenv import load_dotenv

load_dotenv()
classifiaction_model=ChatGroq(model='llama-3.1-8b-instant')

class Models_selection(BaseModel):
    model : Literal['Understanding and Explaination','Creative Writing','Reading document','Prompt conversion']=Field(description='Classify the prompt into one of the following litteral')

state=StateGraph()

