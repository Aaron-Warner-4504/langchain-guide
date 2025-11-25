import os
from langchain_chroma import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains.retrieval_qa.base import RetrievalQA

# Define persistent directory
curr_dir = os.path.dirname(__file__)
persistent_directory = os.path.join(curr_dir, "db", "chroma_db")

# Define the embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load Chroma vectorstore
db = Chroma(persist_directory=persistent_directory, embedding_function=embedding_model)

# Create retriever
retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 3, "score_threshold": 0.5},
)

# Load LLM from Groq (make sure this model name is valid)
llm = ChatGroq(model="llama-3.3-70b-versatile") 

# Create RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# Define user interaction loop
def main():
    print(" AI Agent with Groq is ready! Type 'exit' to quit.")
    print("-" * 100)

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in ["exit", "quit", "bye"]:
                print("Goodbye!")
                break

            if not user_input:
                print("Please enter a question or command.")
                continue

            # Answer the question using LLM + retriever
            result = qa_chain(user_input)

            print("\n Answer:")
            print(result["result"])

            print("\n Relevant Documents:")
            for i, doc in enumerate(result["source_documents"], 1):
                print(f"\nDocument {i}:\n{doc.page_content}")
                print(f"Source: {doc.metadata.get('source', 'Unknown')}\n")

        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
