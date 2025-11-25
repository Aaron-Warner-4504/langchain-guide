
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,SystemMessage
load_dotenv()


llm=ChatGroq(
    
    model="llama-3.3-70b-versatile"
)
messages=[
    SystemMessage(content="You are a helpful assistant that can answer questions and gives precise to the point answers.No bluff ,nothing extra just answer,no extra words"),
    HumanMessage(content="tell me in detail How to master langgraph?")
]
#To call llm use function invoke
result=llm.invoke(messages)

print(result.content)