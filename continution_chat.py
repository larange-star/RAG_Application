from rag_backend import workflow,config

while(True):
    input={"messages":input('You: ')}
    if(input=='exit' or input=='bye'):
        print('Meet you next time Bye!')
        break
    response=workflow.invoke(input=input,config=config)
    print('AI: ',response)