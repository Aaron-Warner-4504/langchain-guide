from langchain_core.messages import SystemMessage, HumanMessage,AIMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
messages=[
    SystemMessage("You are an expert in Agentic Ai"),
    HumanMessage("Give me tips to master langchain")
]

llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
result= llm.invoke(messages)
print(result.content)