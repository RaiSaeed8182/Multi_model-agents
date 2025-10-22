import streamlit as st 
import os 
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.runnables import RunnableLambda
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
import pandas as pd 
import torch

# SQL Agent imports
from langchain.agents import create_sql_agent
from langchain.sql_database import SQLDatabase
from langchain.agents.agent_types import AgentType
from langchain.agents.agent_toolkits import SQLDatabaseToolkit
from sqlalchemy import create_engine
import sqlite3
from langchain_openai import ChatOpenAI

st.set_page_config(page_title="Multi-Agent ChatBot", page_icon="🤖")
st.title("🤖 Multi-Agent ChatBot: Database + Disease Info")

# =====================================================
# 🔹 Configuration
# =====================================================
load_dotenv()

# MySQL configuration
MYSQL_CONFIG = {
    'user': 'root',
    'password': 'Rai#4017',
    'host': 'localhost',
    'database': 'sale'
}

# API Keys
openai_api_key = st.sidebar.text_input(label="OpenAI API Key", type="password", 
                                      help="Enter your OpenAI API key for SQL agent")
groq_api_key = st.sidebar.text_input(label="Groq API Key", type="password", 
                                    value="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",
                                    help="Enter your Groq API key for disease chatbot")

if not openai_api_key or not groq_api_key:
    st.info("Please add both API keys in the sidebar")
    st.stop()

# =====================================================
# 🔹 Initialize LLMs
# =====================================================
try:
    # SQL Agent LLM
    sql_llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0,
        streaming=False, 
        openai_api_key=openai_api_key
    )
    
    # Disease Chatbot LLM
    disease_llm = ChatGroq(model="llama-3.1-8b-instant", groq_api_key=groq_api_key)
    
    st.success("✅ Both LLMs initialized successfully!")
except Exception as e:
    st.error(f"❌ Error initializing LLMs: {e}")
    st.stop()

# =====================================================
# 🔹 Setup SQL Agent
# =====================================================
@st.cache_resource(ttl="2h")
def configure_mysql_db():
    """Establishes connection to the MySQL database."""
    try:
        connection_string = f"mysql+mysqlconnector://{MYSQL_CONFIG['user']}:{MYSQL_CONFIG['password']}@{MYSQL_CONFIG['host']}/{MYSQL_CONFIG['database']}"
        engine = create_engine(connection_string)
        db = SQLDatabase(engine)
        st.success('✅ Database connection successful!')
        return db
    except Exception as e:
        st.error(f"❌ Connection Error: {e}")
        return None

# Initialize database connection
db = configure_mysql_db()
if db is None:
    st.warning("⚠️ SQL Agent will be disabled - Database connection failed")

# Create SQL agent if database is available
sql_agent = None
if db is not None:
    try:
        toolkit = SQLDatabaseToolkit(db=db, llm=sql_llm)
        sql_agent = create_sql_agent(
            llm=sql_llm,
            toolkit=toolkit,
            verbose=True,
            agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            handle_parsing_errors=True
        )
        st.success("✅ SQL Agent created successfully!")
    except Exception as e:
        st.error(f"❌ Error creating SQL agent: {e}")

# =====================================================
# 🔹 Setup Disease Chatbot (RAG)
# =====================================================
@st.cache_resource(ttl="2h")
def setup_disease_rag():
    """Setup the disease chatbot with RAG."""
    try:
        # Load and prepare CSV
        df = pd.read_csv(r"C:\Users\Prime Laptops\Desktop\Alzhemers\first_100_chat_data.csv")
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        df["text"] = df["Questions"] + " " + df["Answers"]
        df.to_csv(r"C:\Users\Prime Laptops\Desktop\Alzhemers\combined_chat_data.csv", index=False)

        loader = CSVLoader(
            file_path=r"C:\Users\Prime Laptops\Desktop\Alzhemers\combined_chat_data.csv",
            source_column="text",
            encoding="utf-8"
        )
        docs = loader.load()

        # Split + Embed + Chroma DB
        text_spliter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        final_docs = text_spliter.split_documents(docs)

        # Embedding setup
        device = "cuda" if torch.cuda.is_available() else "cpu"
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        
        embedding = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )

        db_rag = Chroma.from_documents(final_docs, embedding=embedding)
        retriever = db_rag.as_retriever()

        # Prompts
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )

        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        # Create history-aware retriever
        history_aware_retriever = create_history_aware_retriever(disease_llm, retriever, contextualize_q_prompt)

        # Answer prompt
        qa_system_prompt = """You are a helpful assistant for Alzheimer's patients and caregivers. 
        Use the following pieces of retrieved context to answer the question. 
        If you don't know the answer, say that you don't know. 
        Be empathetic, clear, and supportive in your responses.
        Pay attention to the chat history and remember personal details mentioned by the user.

        {context}"""

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        # Create chains
        question_answer_chain = create_stuff_documents_chain(disease_llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        
        st.success("✅ Disease Chatbot (RAG) setup successfully!")
        return rag_chain
        
    except Exception as e:
        st.error(f"❌ Error setting up disease chatbot: {e}")
        return None

# Setup disease chatbot
disease_rag_chain = setup_disease_rag()

# =====================================================
# 🔹 Agent Router Function
# =====================================================
def route_query(query: str) -> str:
    """Determine which agent should handle the query."""
    query_lower = query.lower()
    
    # SQL-related keywords
    sql_keywords = [
        'database', 'table', 'query', 'sql', 'select', 'insert', 'update', 'delete',
        'customers', 'sales', 'orders', 'products', 'data', 'records', 'show me',
        'list all', 'count', 'sum', 'average', 'total', 'find', 'search in database'
    ]
    
    # Disease-related keywords
    disease_keywords = [
        'alzheimer', 'dementia', 'memory', 'caregiver', 'patient', 'symptoms',
        'treatment', 'medication', 'care', 'support', 'help', 'disease', 'health',
        'medical', 'doctor', 'hospital', 'therapy', 'cognitive', 'brain'
    ]
    
    # Count matches
    sql_score = sum(1 for keyword in sql_keywords if keyword in query_lower)
    disease_score = sum(1 for keyword in disease_keywords if keyword in query_lower)
    
    # Route based on scores
    if sql_score > disease_score and sql_agent is not None:
        return "sql"
    elif disease_score > 0 and disease_rag_chain is not None:
        return "disease"
    else:
        # Default to disease if both scores are equal or no clear match
        return "disease" if disease_rag_chain is not None else "sql"

# =====================================================
# 🔹 Session Management
# =====================================================
if "store" not in st.session_state:
    st.session_state.store = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    """Get or create chat history for a session"""
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

# =====================================================
# 🔹 Create Agents with History
# =====================================================
sql_agent_with_history = None
disease_agent_with_history = None

if sql_agent is not None:
    sql_agent_with_history = RunnableWithMessageHistory(
        sql_agent,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history"
    )

if disease_rag_chain is not None:
    disease_agent_with_history = RunnableWithMessageHistory(
        disease_rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history"
    )

# =====================================================
# 🔹 Streamlit UI
# =====================================================
session_id = st.text_input("Enter your session ID:", value="user1")

# Agent selection
agent_mode = st.radio(
    "Choose agent mode:",
    ["Auto (Smart Routing)", "SQL Agent Only", "Disease Chatbot Only"],
    help="Auto mode will intelligently route your queries to the appropriate agent"
)

# Get chat history for current session
chat_history = get_session_history(session_id)

# =====================================================
# 🔹 Show Previous Messages
# =====================================================
if len(chat_history.messages) > 0:
    st.write("### Previous Chat:")
    for msg in chat_history.messages:
        role = "🧑 You:" if isinstance(msg, HumanMessage) else "🤖 Assistant:"
        st.write(f"{role} {msg.content}")

# Clear chat history button
if st.button("🗑️ Clear Chat History"):
    chat_history.clear()
    st.rerun()

# =====================================================
# 🔹 Chat Input
# =====================================================
question = st.chat_input("Ask about your database or Alzheimer's disease...")

if question:
    # Display user message
    st.write(f"🧑 You: {question}")
    
    try:
        # Determine which agent to use
        if agent_mode == "Auto (Smart Routing)":
            selected_agent = route_query(question)
            st.info(f"🤖 Routing to: {'SQL Agent' if selected_agent == 'sql' else 'Disease Chatbot'}")
        elif agent_mode == "SQL Agent Only":
            selected_agent = "sql"
        else:
            selected_agent = "disease"
        
        # Use invoke with proper config
        config = {"configurable": {"session_id": session_id}}
        
        if selected_agent == "sql" and sql_agent_with_history is not None:
            response = sql_agent_with_history.invoke(
                {"input": question},
                config=config
            )
            answer = response["output"] if "output" in response else str(response)
            
        elif selected_agent == "disease" and disease_agent_with_history is not None:
            response = disease_agent_with_history.invoke(
                {"input": question},
                config=config
            )
            answer = response["answer"]
            
        else:
            answer = "Sorry, the requested agent is not available. Please check your configuration."
        
        # Manually add messages to history
        chat_history.add_user_message(question)
        chat_history.add_ai_message(answer)
        
        # Show Assistant reply
        st.write(f"🤖 Assistant: {answer}")
        
    except Exception as e:
        st.error(f"Error: {e}")
        # Fallback response
        fallback_response = "I encountered an error. Please try rephrasing your question or check your configuration."
        st.write(f"🤖 Assistant: {fallback_response}")
        chat_history.add_user_message(question)
        chat_history.add_ai_message(fallback_response)

# =====================================================
# 🔹 Sidebar Info
# =====================================================
st.sidebar.markdown("---")
st.sidebar.markdown("### Agent Status")
st.sidebar.write(f"**SQL Agent:** {'✅ Active' if sql_agent is not None else '❌ Disabled'}")
st.sidebar.write(f"**Disease Chatbot:** {'✅ Active' if disease_rag_chain is not None else '❌ Disabled'}")

st.sidebar.markdown("### Database Info")
st.sidebar.write(f"**Host:** {MYSQL_CONFIG['host']}")
st.sidebar.write(f"**Database:** {MYSQL_CONFIG['database']}")

st.sidebar.markdown("### Session Info")
st.sidebar.write(f"**Current Session:** {session_id}")
st.sidebar.write(f"**Messages in session:** {len(chat_history.messages)}")

# Show available sessions
if len(st.session_state.store) > 1:
    st.sidebar.markdown("### Other Sessions")
    for sid in st.session_state.store.keys():
        if sid != session_id:
            message_count = len(st.session_state.store[sid].messages)
            st.sidebar.write(f"📝 {sid} ({message_count} messages)")

# =====================================================
# 🔹 Usage Examples
# =====================================================
st.sidebar.markdown("---")
st.sidebar.markdown("### Usage Examples")

st.sidebar.markdown("**For Database Queries:**")
st.sidebar.write("• 'List all customers'")
st.sidebar.write("• 'Show me sales data'")
st.sidebar.write("• 'Count total orders'")

st.sidebar.markdown("**For Disease Info:**")
st.sidebar.write("• 'What are Alzheimer's symptoms?'")
st.sidebar.write("• 'How to care for dementia patients?'")
st.sidebar.write("• 'Memory loss treatment options'")