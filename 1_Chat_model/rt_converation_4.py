from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage

load_dotenv()

llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
sys_message=SystemMessage("You are a helpful AI assistant who gives precise to the point answers no extra chunk.Keep your answers short")
chat_history=[]
chat_history.append(sys_message)
while(True):
    query=input("You: ")
    if (query.lower()=='exit'):
        break

    chat_history.append(HumanMessage(query))

    #Get Ai response
    result= llm.invoke(chat_history)
    
    print("AI Response: "+ result.content)

    chat_history.append(AIMessage(result.content))
print("\n-----------------------Message History---------------------------\n")
print(chat_history)
