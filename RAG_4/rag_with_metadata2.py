import os 
from langchain_chroma import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
#from langchain.embeddings import OllamaEmbeddings

#Define persistant directory
curr_dir=os.path.dirname(__file__)
persistent_directory=os.path.join(curr_dir,"db","chroma_db")

#Defining the embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


#Load the existing vector store with embedding function
db=Chroma(persist_directory=persistent_directory,embedding_function=embedding_model) 

#Define user question
query="Where does Gandalf meet Frodo? "

#Retrive relevant documents based on the query
retriver=db.as_retriever(
    search_type = "similarity_score_threshold",
    search_kwargs = {"k":3,"score_threshold":0.5},
)

relevant_docs=retriver.invoke(query)

#Dispalying Relevant results with metadata
print("\n -----------------Relevant Documents---------------")
for i,doc in enumerate(relevant_docs,1):
    print(f"Document {i} :\n {doc.page_content}\n")
    if doc.metadata:
        print(f"Source:{doc.metadata.get('source','Unknown')}\n")