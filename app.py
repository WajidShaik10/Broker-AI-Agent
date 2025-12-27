import streamlit as st
import time
from agent_system import AgenticBroker  # Import your existing backend

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Agentic AI Broker",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- HEADER & STYLE ---
st.markdown("""
    <style>
    .stChatMessage {font-family: 'Inter', sans-serif;}
    .stCodeBlock {border-radius: 10px;}
    </style>
    """, unsafe_allow_html=True)

st.title("🤖 Agentic AI Broker")
st.caption("🚀 Powered by Qwen 2.5 (72B) & ChromaDB | Multi-Broker Support: Binance, Robinhood, IBKR")

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Configuration")
    st.info("System Status: **ONLINE**")

    st.markdown("### 🧠 Model Info")
    st.text("Provider: Hugging Face")
    st.text("Model: Qwen 2.5-72B")
    st.text("Vector DB: ChromaDB (BGE-M3)")
    
    st.markdown("### 📚 Supported Brokers")
    st.success("✅ Binance Spot API")
    st.success("✅ Robinhood API")
    st.success("✅ Interactive Brokers (IBKR)")

    st.markdown("---")
    st.markdown("### 🔍 Broker Filter")
    broker_filter = st.selectbox(
        "Filter by broker (optional):",
        ["All Brokers", "Binance_Spot", "Robinhood", "IBKR"],
        help="Select a specific broker to filter results, or 'All Brokers' to search across all documentation."
    )
    # Convert to None for "All Brokers" or use the selected broker name
    selected_broker = None if broker_filter == "All Brokers" else broker_filter

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 📝 Suggested Queries")
    st.markdown("**Binance:**")
    st.code("Get BTC/USDT price using Binance API")
    st.markdown("**Robinhood:**")
    st.code("How do I authenticate with Robinhood API?")
    st.markdown("**IBKR:**")
    st.code("Place an order using Interactive Brokers API")
    st.markdown("**General:**")
    st.code("Compare WebSocket implementations")


# --- INITIALIZE AGENT (Cached) ---
# We use cache_resource so it doesn't reload the 1GB Vector DB on every click
@st.cache_resource
def load_agent():
    print("🔄 Loading Agent Backend...")
    return AgenticBroker()


# Show a spinner while loading (only happens once)
if "agent" not in st.session_state:
    with st.spinner("🔌 Connecting to Neural Engine..."):
        st.session_state.agent = load_agent()
        st.success("System Ready!")
        time.sleep(1)

# --- CHAT HISTORY ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant",
         "content": "Hello! I am your Multi-Broker Quant Developer Assistant. I can help you with:\n\n- **Binance Spot API** - Trading, WebSocket, order management\n- **Robinhood API** - Authentication, orders, quotes\n- **Interactive Brokers (IBKR)** - TWS API, Web API, trading\n\nAsk me to write trading scripts, explain API endpoints, or compare implementations across brokers. You can also filter by a specific broker using the sidebar!"}
    ]

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- USER INPUT ---
if prompt := st.chat_input("Ask for code (e.g., 'Write a script to get recent trades')"):
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        spinner_text = "🧠 Reasoning & Writing Code..."
        if selected_broker:
            spinner_text += f" (Filtered: {selected_broker})"
        with st.spinner(spinner_text):
            try:
                # Call backend with optional broker filter
                response = st.session_state.agent.generate_solution(prompt, broker_filter=selected_broker)

                # Stream the response (simulated typing effect)
                message_placeholder.markdown(response)
            except Exception as e:
                message_placeholder.error(f"Error: {str(e)}")

    # 3. Save Assistant Message
    st.session_state.messages.append({"role": "assistant", "content": response})