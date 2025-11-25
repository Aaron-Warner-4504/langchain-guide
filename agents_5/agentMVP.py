from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain import hub
from langchain.agents import create_react_agent,AgentExecutor,tool
from langchain.schema.output_parser import StrOutputParser
import datetime
from langchain_community.tools import TavilySearchResults
from langchain_tavily import TavilySearch
from langchain.schema.runnable import RunnableLambda,RunnableParallel
from typing import Union

load_dotenv()
tavily_search_tool= TavilySearch(
        max_results=5,
        topic='general',
    )

my_prompt_template = PromptTemplate(
    input_variables=["input", "agent_scratchpad"],
    template="""
You are an AI assistant.

When answering, respond ONLY with the final answer.
Do NOT include thoughts, explanations, or any extra text.
Use this exact format:

Final Answer: <your answer here>

{agent_scratchpad}
Question: {input}
Answer:
"""
)



@tool
def get_system_time(format:str="%Y-%m-%d %H:%M:%S"):
    """Provides current date and time"""
    curr_time=datetime.datetime.now()
    formatted_time=curr_time.strftime(format)
    return formatted_time

@tool
def tavily_search(query: Union[str,dict])->str:
    """This tool does deep research across the given query"""

    
    try:
        return tavily_search_tool.invoke(query)
    except Exception as e:
        return f"Error: {e}"


@tool
def llm_query(query: Union[str,dict])->str:
    """This tool gives general information across the given query"""
    
    return llm.invoke(query)
@tool
def combine_results(query: Union[str,dict])->str:
    """Runs both Tavily and LLM on the query and merges results"""
    
    return combine_chain.invoke({"input":query})

tavily_chain = RunnableLambda(lambda x: tavily_search({"query": x["input"]}))

llm_chain=(RunnableLambda(lambda x:llm_query(x)))
combine_chain = (
    RunnableParallel(branches={"research": tavily_chain, "general": llm_chain}) |
    RunnableLambda(lambda x: f"Tavily Research:\n{x.get('research')}\n\nLLM Answer:\n{x.get('general')}")
)

    
llm=ChatGroq(model="deepseek-r1-distill-llama-70b")
prompt_template=hub.pull("hwchase17/react") or my_prompt_template
tools=[get_system_time,combine_results,tavily_search,llm_query]
agent=create_react_agent(llm,tools,prompt_template)
agent_executor=AgentExecutor(agent=agent,tools=tools,verbose=True,handle_parsing_errors=True)

while(True):
    user_input=input("You:")
    if(user_input.lower()=="exit"):
        break
    else:
        
        result=agent_executor.invoke({"input":user_input},handle_parsing_errors=True)
        print(result["output"])






