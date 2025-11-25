# PS:  Writing a blog post for a movie :- SEC 1: Plot analysis SEC 2: Character analysis
''' STEPS:
    1.Get Summary of the film
    2.Analyse the plot(chain 1) and analyse the characters(chain 2) simultanously
    3.Combine all the results in one final blog

'''

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnableParallel , RunnableLambda
from langchain.schema.output_parser import StrOutputParser

load_dotenv()

model=ChatGroq(model="llama-3.3-70b-versatile")

#Define prompt template for movue summary
summary_template=ChatPromptTemplate.from_messages([
    ("system","You are a movie critic"),
    ("human","Provide a brief summary of the movie {movie_name}")
])

#Define plot analysis step
def analyse_plot(plot):
    plot_template=ChatPromptTemplate.from_messages([
        ("system","You are movie critic"),
        ("human","Analyze the plot: {plot}. What are its strengths and weaknesses?")
    ])
    return plot_template.format_prompt(plot=plot)

def analyse_characters(characters):
    character_template=ChatPromptTemplate.from_messages([
        ("system","You are a movie critic"),
        ("human","Analyse the characters:{characters}.What are their strengths and weaknesses?")

    ])
    return character_template.format_prompt(characters=characters)

#Combine analysis into final verdict 
def combine_verdict(plot_analysis,character_analysis):
    return f"Plot Analysis:\n {plot_analysis}\n\n Character Analysis:\n{character_analysis}"

#Simplify branches 
plot_branch_chain=(
    RunnableLambda(lambda x:analyse_plot(x)) | model |StrOutputParser()

)

character_branch_chain=(
    RunnableLambda(lambda x:analyse_characters(x)) |model|StrOutputParser()
)

# Create combined chain using LangChain Expression Language(LCEL)
chain=(
    summary_template 
    |model
    |StrOutputParser()
    |RunnableParallel(branches={"plot":plot_branch_chain,"characters":character_branch_chain})
    |RunnableLambda(lambda x:combine_verdict(x["branches"]["plot"],x["branches"]["characters"]))


)

#Run the chain
result=chain.invoke({"movie_name":"Mumbai Pune Mumbai"})

print(result)
