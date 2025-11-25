from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda
from langchain.prompts import ChatPromptTemplate

load_dotenv()

# Create a model
model= ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

#Define Prompt Templates
animal_facts_template=ChatPromptTemplate.from_messages(
    [
        ("system","You like telling facts and you tell facts about {animal}"),
        ("human","Tell me {count} facts")
    ]
)

#Define a prompt template for translation into french
translation_template=ChatPromptTemplate.from_messages(
    [
        ("system","You are expert in translation. Whatever input user gives you have to translate it into {language}"),

        ("human","Translate {text} into {language}")
    ]
)

prepare_for_translation= RunnableLambda(lambda output:{"text": output,"language":"french"})

#Create a combined chain using Langchain Expression Language(LCEL)
chain = animal_facts_template | model |StrOutputParser() | prepare_for_translation |translation_template |model | StrOutputParser()

#Run the chain
result=chain.invoke({"animal":"dog","count":2})

#Output
print(result)