from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage
load_dotenv()

messages = [

    SystemMessage("You are an ai agentic expert"),
    HumanMessage("Give me roadmap to become ai agent expert")
]

llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
result=llm.invoke(messages)
print("Chat response of llama 3.3: \n"+result.content)


llm= ChatOllama(model="tinyllama")
result= llm.invoke(messages)
print("Chat response of tinyllama:\n"+result.content)

