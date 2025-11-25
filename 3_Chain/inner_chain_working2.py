from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnableLambda,RunnableSequence
from langchain_groq import ChatGroq

load_dotenv()

#Creating Groq model
model=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

#Define prompts templates
prompt_template= ChatPromptTemplate.from_messages(
    [
        (
            "system","You are an expert of {animal} and you tell mind bogling facts about {animal}"
        ),
        (
            "human","Tell me {count} facts."
        )
    ]
)

# Without using pipe operator we achieve chaining using Runnable Lambda and RunnableSequence
# RunnableLambda gives reusable output by executing a task