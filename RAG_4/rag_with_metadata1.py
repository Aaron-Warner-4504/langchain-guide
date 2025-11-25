import os
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

curr_dir= os.path.dirname(os.path.abspath(__file__))

books_dir=os.path.join(curr_dir,"documents")
db_dir=os.path.join(curr_dir,"db")
persistent_dir=os.path.join(db_dir,"chroma_db_with_metadata")

print(f"Books directory:{books_dir}")
print(f"Persistant directory:{persistent_dir}")

#Check if chroma vector store already exists
if not os.path.exists(persistent_dir):
    print("Persistent Idrectory does not exists. Initializing vector stores.....")

    #Ensure the book directory exists
    if not os.path.exists(books_dir):
        raise FileNotFoundError(
            f"The directory {books_dir} does not exists. Please check the path"

        )
    
    #List all text files in the directory
    book_files=[f for f in os.listdir(books_dir) if f.endswith(".txt")]

    #Read the text content from each file and store it with metadata
    documents=[]
    for book_file in book_files:
        file_path=os.path.join(books_dir,book_file)
        loader=TextLoader(file_path)
        book_docs=loader.load()
        for doc in book_docs:
            #Add meta data to each document indicating its source
            doc.metadata={"source":book_file}
            documents.append(doc)

    #Split the documents into chunk
    text_splitter=CharacterTextSplitter(chunk_size=1000,chunk_overlap=50)
    docs=text_splitter.split_documents(documents)

    #Display the information about the split documents
    print("\n----------Document Chunks Information--------")
    print(f"Number of document chunks:{len(docs)}") 


    #Create embeddings
    print("\n--------Creating embeddings--------")
    embeddings=HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2"
    )
    print("\n---------Finished creating embeddings")

    #Create the vector store and persist it
    print("\n------------Creating and persisting vector store----------")
    db=Chroma.from_documents(
        docs,embeddings,persist_directory=persistent_dir)
    print("\n--------------Finished creating and persisting vector store----------")

else:
    print("Vector store already exists.No need to initialize.")    
         

