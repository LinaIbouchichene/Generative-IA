import os
import chainlit as cl
from dotenv import load_dotenv # Ajouté pour le local
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import FAISS
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import Tool
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.config import RunnableConfig

# CHARGEMENT DES CLÉS (LOCAL) 
load_dotenv() # recherche un fichier .env 

# 1. CONFIGURATION
llm = ChatMistralAI(model="mistral-large-latest", temperature=0)
embeddings = MistralAIEmbeddings(model="mistral-embed")

# 2. CHARGEMENT DU RAG 
rag_tool = None
if os.path.exists("faiss_index"):
    try:
        vector_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        retriever = vector_db.as_retriever()
        
        rag_tool = Tool(
            name="recherche_juridique_tif",
            func=lambda q: retriever.invoke(q),
            description="Recherche des informations dans les documents PDF de Tif."
        )
        print("Index FAISS chargé localement")
    except Exception as e:
        print(f"Erreur chargement RAG : {e}")

# 3. OUTILS 
search_tool = TavilySearchResults(max_results=5)
tools = [search_tool]
if rag_tool:
    tools.append(rag_tool)

# 4. PROMPT 
prompt = ChatPromptTemplate.from_messages([
    ("system", "Tu es un assistant juridique expert pour Tif. Tu as accès à ses documents et à Internet. Tu es précis et professionnel."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# 5. AGENT 
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

# 6. MÉMOIRE
def get_session_history(session_id: str):
    return SQLChatMessageHistory(
        session_id=session_id, 
        connection_string="sqlite:///memory.db"
    )

agent_with_chat_history = RunnableWithMessageHistory(
    agent_executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

# 7. INTERFACE CHAINLIT
@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("session_id", "session_tif_officielle")
    status = "Par quoi commençons-nous aujourd'hui !" if rag_tool else "⚠️ Prêt (Internet uniquement - dossier faiss_index non trouvé)"
    await cl.Message(content=f"⚖️ **Assistant Juridique Tif (Local)**\n{status}").send()

@cl.on_message
async def main(message: cl.Message):
    session_id = cl.user_session.get("session_id")
    config = RunnableConfig(configurable={"session_id": session_id}, callbacks=[])
        
    res = await cl.make_async(agent_with_chat_history.invoke)(
        {"input": message.content},
        config=config
    )
    await cl.Message(content=res["output"]).send()