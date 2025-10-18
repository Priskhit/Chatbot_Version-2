import streamlit as st
import sqlite3
import uuid
from datetime import datetime, timedelta
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import OllamaLLM

# --- Constants & Configuration ---
DB_PATH = "dedips_ai_history.db"
ROBOT_AVATAR_URL = "🤖"
USER_AVATAR_URL = "👤"
ROBOT_FACE_IMAGE_PATH = "robot_face.jpg"

# --- Database Setup & Management (No changes here) ---
def setup_database():
    """Create a SQLite database and tables with timestamps."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                type TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

def purge_old_data():
    """Delete conversations and messages older than 30 days."""
    thirty_days_ago = datetime.now() - timedelta(days=30)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM conversations WHERE created_at < ?", (thirty_days_ago,))
        cursor.execute("DELETE FROM messages WHERE created_at < ?", (thirty_days_ago,))
        conn.commit()

def get_chat_history(session_id: str) -> ChatMessageHistory:
    history = ChatMessageHistory()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT type, content FROM messages WHERE session_id = ? ORDER BY id ASC", (session_id,))
        for type, content in cursor.fetchall():
            if type == "human":
                history.add_user_message(content)
            elif type == "ai":
                history.add_ai_message(content)
    return history

def add_message_to_db(session_id: str, message_type: str, content: str):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO messages (session_id, type, content) VALUES (?, ?, ?)",
            (session_id, message_type, content)
        )
        cursor.execute("UPDATE conversations SET created_at = CURRENT_TIMESTAMP WHERE session_id = ?", (session_id,))
        conn.commit()

def get_all_conversations():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT session_id, title FROM conversations ORDER BY created_at DESC")
        return cursor.fetchall()

def create_new_conversation(session_id, title):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT OR IGNORE INTO conversations (session_id, title) VALUES (?, ?)", (session_id, title))
        conn.commit()

def get_cross_conversation_memory():
    """Fetches the last few messages from the most recent conversation to use as memory."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT session_id FROM conversations ORDER BY created_at DESC LIMIT 1")
        last_session = cursor.fetchone()
        if not last_session:
            return ""
        
        cursor.execute("SELECT type, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 4", (last_session[0],))
        messages = reversed(cursor.fetchall())
        
        memory_prompt = " For your information, here is a summary of the user's most recent conversation:\n"
        for type, content in messages:
            memory_prompt += f"- The {'user' if type == 'human' else 'AI'} said: '{content}'\n"
            
        return memory_prompt
    return ""

# --- Main App ---
setup_database()
purge_old_data()

# --- Advanced UI Configuration ---
st.set_page_config(page_title="Dedips AI", layout="wide")

def apply_custom_css():
    st.markdown(f"""
    <style>
        /* Main Gradient Background */
        .stApp {{
            background: linear-gradient(135deg, #1e1e2e, #2a2a3a, #1e1e2e);
            color: #e0e0e0;
        }}
        /* Sidebar Styling */
        .st-emotion-cache-16txtl3 {{
            background-color: rgba(42, 42, 58, 0.7);
            border-right: 1px solid #4a00e0;
        }}
        .st-emotion-cache-16idsys p {{
            color: #e0e0e0;
        }}
        
        /* Robot Animations */
        @keyframes float {{
            0% {{ transform: translateY(0px); }}
            50% {{ transform: translateY(-20px); }}
            100% {{ transform: translateY(0px); }}
        }}
        @keyframes pulse {{
            0% {{ filter: drop-shadow(0 0 5px rgba(142, 45, 226, 0.4)); }}
            50% {{ filter: drop-shadow(0 0 20px rgba(142, 45, 226, 0.8)); }}
            100% {{ filter: drop-shadow(0 0 5px rgba(142, 45, 226, 0.4)); }}
        }}
        .robot-container img {{
            animation: float 6s ease-in-out infinite, pulse 2.5s ease-in-out infinite;
        }}

        /* Make chat paragraph text white */
        div[data-testid="stChatMessageContent"] p {{
            color: #FFFFFF;
        }}

        /* NEW: Make chat list item text white */
        div[data-testid="stChatMessageContent"] li {{
            color: #FFFFFF;
        }}
    </style>
    """, unsafe_allow_html=True)

apply_custom_css()

# --- Sidebar (No changes here) ---
with st.sidebar:
    st.title("Dedips AI")
    st.write("Your Intelligent Assistant")
    
    if st.button("➕ New Chat"):
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.subheader("Conversation History")
    conversations = get_all_conversations()
    for session_id, title in conversations:
        if st.button(title, key=session_id):
            st.session_state.session_id = session_id
            st.rerun()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# --- Layout Definition ---
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Chat with Dedips AI")
    
    # --- LangChain Logic (No changes here) ---
    llm = OllamaLLM(model="mistral")
    
    chat_history_for_check = get_chat_history(st.session_state.session_id).messages
    memory_context = ""
    if not chat_history_for_check:
        memory_context = get_cross_conversation_memory()

    system_prompt = f"You are a helpful assistant named Dedips AI.{memory_context} Answer the user's questions based on the current conversation and this memory."

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("placeholder", "{chat_history}"),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm
    chain_with_history = RunnableWithMessageHistory(
        chain,
        lambda session_id: get_chat_history(session_id),
        input_messages_key="question",
        history_messages_key="chat_history",
    )

    for message in chat_history_for_check:
        with st.chat_message(message.type, avatar=ROBOT_AVATAR_URL if message.type == "ai" else USER_AVATAR_URL):
            st.markdown(message.content)

    if user_input := st.chat_input("Ask me anything..."):
        if not chat_history_for_check:
            create_new_conversation(st.session_state.session_id, user_input[:50])

        with st.chat_message("human", avatar=USER_AVATAR_URL):
            st.markdown(user_input)
        
        with st.chat_message("ai", avatar=ROBOT_AVATAR_URL):
            config = {"configurable": {"session_id": st.session_state.session_id}}
            with st.spinner("Thinking..."):
                response_stream = chain_with_history.stream({"question": user_input}, config=config)
                full_response = st.write_stream(response_stream)

        add_message_to_db(st.session_state.session_id, "human", user_input)
        add_message_to_db(st.session_state.session_id, "ai", full_response)
        
        if not chat_history_for_check:
            st.rerun()

with col2:
    st.markdown("<div class='robot-container'>", unsafe_allow_html=True)
    try:
        st.image(ROBOT_FACE_IMAGE_PATH, use_container_width=True)
    except FileNotFoundError:
        st.warning("Please add the 'robot_face.jpg' image to your project folder.")
    st.markdown("</div>", unsafe_allow_html=True)
