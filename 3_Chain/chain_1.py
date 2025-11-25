from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()

model=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
prompt_template=ChatPromptTemplate.from_messages(
    [
        (
            "system","You are a facts expert who knows interesting facts about  {animal}."
        ),
        (
            "human","Tell me {fact_count} facts."
        )
    ]
)

# Create the combined chain using Langchain Expression 
chain = prompt_template | model | StrOutputParser() #StrOutputParser will extract only the content property from the content
#Chain = prompt_template | model 
# | is the pipe operator that connects different tasks 

# Run the Chain
result = chain.invoke({"animal":"Cat" , "fact_count": 2}) 
print(result)
