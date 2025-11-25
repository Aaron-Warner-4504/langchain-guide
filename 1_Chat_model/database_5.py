from google.cloud import firestore
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage , AIMessage , HumanMessage
from langchain_google_firestore import FirestoreChatMessageHistory
load_dotenv()


PROJECT_ID = "langchain-ad165"
SESSION_ID = "user_session_new"  # This can be username or unique ID
COLLECTION_NAME = "chat_history"

# Initialize Firestore client
print("Initializing the Firestore client.....\n")
client = firestore.Client(project=PROJECT_ID)

#Initialize chat message history
print("Initializing Chat message history...\n")
chat_history=FirestoreChatMessageHistory(
    session_id=SESSION_ID,
    collection=COLLECTION_NAME,
    client=client,

)
print("Chat History Initialized....")

print("Current Chat History: ", chat_history.messages)

#Initialize the chat model
model=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
print("Start Chatting with AI('exit' to quit):\n")

while(True):
    human_input=input("You: ")
    if(human_input=='exit'):
        break
    chat_history.add_user_message(human_input)

    ai_response=model.invoke(chat_history.messages)
    chat_history.add_ai_message(ai_response.content)

    print(f"AI response :{ai_response.content}")
    