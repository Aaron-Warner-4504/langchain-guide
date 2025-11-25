import os
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.embeddings import OllamaEmbeddings

curr_dir=os.path.dirname(os.path.abspath(__file__))
file_path=os.path.join(curr_dir,"documents","lord_of_the_rings.txt")
persistant_directory=os.path.join(curr_dir,"db","chroma_db")

# Use a local model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
emb_model=OllamaEmbeddings(
    model="nomic-embed-text"
)

#Checking if chroma vector store already exists
if not os.path.exists(persistant_directory):
    print("Persistant directrory does not exists.Initializing vector store......\n")

    #Ensure the text file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"The file {file_path} does not exists.PLease check the path.\n"
        )

    #Reading the text content from the file
    loader=TextLoader(file_path,encoding='utf-8')
    documents=loader.load()

    #Split the documents into chunks
    text_splitter=CharacterTextSplitter(chunk_size=1000,chunk_overlap=50)
    docs=text_splitter.split_documents(documents)

    #Display the information about split document 
    print("\n --------------Document Chunk Information------------\n")
    print(f"Number of document chunks:{len(docs)}\n")
    print(f"Sample Chunk:\n{docs[0].page_content}\n")

    #Create Embeddings
    print("-----------------Creating Embeddings-----------------\n")
    embeddings=OpenAIEmbeddings(
        model="text-embedding-3-small"

    )#Update to valid embedding model if required

    print("\n ------------------Finished Creating Embeddings-----------------")
    #Create the vectore storeand persists it automatically
    print("\n------------------Creating vector store--------------")
    db=Chroma.from_documents(
        docs,embedding_model,persist_directory=persistant_directory
    )
    print("\n--------------------Finished Creating Vector Store-------------")

else:
    print("Vector Store already exists. No need to initialize")

