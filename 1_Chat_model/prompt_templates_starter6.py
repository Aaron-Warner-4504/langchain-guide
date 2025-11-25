from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()

llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

template="Write a {tone} email to {company} expressing interest in the {position} position, mentioning {skill} as key strength.In regards give my name as {name} .Keep it to 6 lines max"

prompt_template=ChatPromptTemplate.from_template(template)
prompt=prompt_template.invoke({
    "tone":"professional",
    "company":"OpenAI",
    "position":"Research Engineer",
    "skill":"machine learning and NLP",
    "name": "Kabir Singh"

})

result=llm.invoke(prompt)
print(result.content)
 
