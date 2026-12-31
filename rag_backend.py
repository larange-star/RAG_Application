from langchain_groq import ChatGroq
from pydantic import BaseModel,Field
from langchain_core.prompts import PromptTemplate
from typing import Literal,TypedDict,Annotated
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_community.tools import tool,DuckDuckGoSearchResults
from dotenv import load_dotenv
import os
load_dotenv()
api_key=os.getenv('GROQ_API_KEY')

classifiaction_model=ChatGroq(model='openai/gpt-oss-120b',api_key=api_key)
class RAG_states(TypedDict):
    messages: Annotated[BaseMessage,add_messages]
    classification: str
    model_name: str
memory=InMemorySaver()
class Prompt_classification(BaseModel):
    model : Literal['Understanding and Explaination','Creative Writing','Reading document','Prompt conversion']=Field(description='Classify the prompt into one of the following litteral')

model_structured=classifiaction_model.with_structured_output(Prompt_classification)
def classifying_prompt(state: RAG_states):
    prompt=PromptTemplate(
        template='Classify the following prompt:\n{input}',
        input_variables=['input']
    )
    formated=prompt.format(input=state['messages'])
    classification=model_structured.invoke(formated)
    return {'classification':classification.model}

search_tool = DuckDuckGoSearchResults(max_results=3,backend="duckduckgo")

@tool
def calculator(value1,value2,operator):
    """"
    This tool calculate two values on the basis of operator
    supported operations add , product , difference and divide
    """
    if operator=='add':
        return value1+value2
    elif operator=='product':
        return value1*value2
    elif operator=='difference':
        return value1-value2
    elif operator =='divide':
        return value1/value2
    else:
        return 'Operator is not found'

tools=[calculator,search_tool]


def model_response(state: RAG_states):
    model=ChatGroq(model=state['model_name'],api_key=api_key).bind_tools(tools)
    prompt=PromptTemplate(
        template='{chat}',
        input_variables=['chat']
    )
    formated=prompt.format(chat=state['messages'])
    response=model.invoke(formated)
    return {'messages':response}

def model_selection(state:RAG_states) :
    if(state['classification']=='Understanding and Explaination' or state['classification']=='Reading document'):
        return {'model_name':'openai/gpt-oss-120b'}
    elif(state['classification']=='Creative Writing'):
        return  {'modle_name':'qwen/qwen3-32b'}
    else:
        return {'modle_name':'openai/gpt-oss-20b'}



state=StateGraph(RAG_states)
state.add_node('classifying_prompt',classifying_prompt)
state.add_node('tools',ToolNode(tools,handle_tool_errors=True))
state.add_node('model_selection',model_selection)
state.add_node('model_response',model_response)
state.add_edge(START,'classifying_prompt')
state.add_edge('classifying_prompt','model_selection')
state.add_edge('model_selection','model_response')
state.add_conditional_edges('model_response',tools_condition)
state.add_edge('tools','model_response')
state.add_edge('model_response',END)

workflow=state.compile(checkpointer=memory)
config={'configurable':{'thread_id':'1'}}

input={
    'messages':'Tell me the news of today in pakistan'
}
response=workflow.invoke(input=input,config=config)
print(response['messages'][-1].content)
