from rag_backend import workflow,config
from langchain_core.messages import HumanMessage

while(True):
    u_input=input('You: ')
    if(u_input=='exit' or u_input=='bye'):
        print('AI: Meet you next time Bye!')
        break
    response=workflow.invoke(input={'messages':[HumanMessage(content=u_input)]},config=config)
    print('AI: ',response['messages'][-1].content)