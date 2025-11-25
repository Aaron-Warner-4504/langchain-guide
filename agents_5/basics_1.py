from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain import hub
from langchain.agents import create_react_agent,AgentExecutor,tool
import datetime
from langchain_tavily import TavilySearch 
load_dotenv()

@tool
def get_system_time(format:str="%Y-%m-%d %H:%M:%S"):
    """ Provides current date and time """
    curr_time=datetime.datetime.now()
    formatted_time=curr_time.strftime(format)
    return formatted_time

@tool
def tavily_search(query:str):
    """This tool does deep research across the given query"""
    tavily_search_tool= TavilySearch(
        max_results=5,
        topic='general',
    )
    
    
    
    result=tavily_search_tool.invoke(query)
    return result

llm=ChatGroq(model="llama-3.3-70b-versatile")

query="What is Langgraph?How to learn it?"
prompt_template=hub.pull("hwchase17/react")

tools=[get_system_time,tavily_search]
agent=create_react_agent(llm,tools,prompt_template)

agent_executer=AgentExecutor(agent=agent,tools=tools,verbose=True)
agent_executer.invoke({"input":query})
