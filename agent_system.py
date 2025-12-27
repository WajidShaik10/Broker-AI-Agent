import os
import warnings
import re
from huggingface_hub import InferenceClient
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Suppress warnings
warnings.filterwarnings("ignore")


class AgenticBroker:
    def __init__(self):
        print("🤖 [System] Initializing Agentic RAG (Model: Qwen 2.5 - 72B)...")

        # 1. AUTHENTICATION
        self.api_token = os.getenv("HUGGINGFACE_API_TOKEN", "your-token-here")

        # 2. Load Vector DB
        print("📂 [Database] Loading Context...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="BAAI/bge-m3",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        self.vector_db = Chroma(
            persist_directory="./chroma_db",
            embedding_function=self.embedding_model,
            collection_name="broker_docs"
        )
        self.retriever = self.vector_db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}  # Increased to get more context for multi-broker
        )
        
        # Supported brokers
        self.supported_brokers = ["Binance_Spot", "Binance", "Robinhood", "IBKR", "Interactive Brokers"]

        # 3. Initialize Client (Using the Smartest Open Source Model)
        self.model_id = "Qwen/Qwen2.5-72B-Instruct"

        self.client = InferenceClient(
            token=self.api_token,
            timeout=120
        )

    def detect_broker_from_query(self, query):
        """
        Detect which broker(s) the user is asking about from the query.
        
        Returns:
            List of detected broker names, or empty list if none detected
        """
        query_lower = query.lower()
        detected = []
        
        # Broker name mappings
        broker_patterns = {
            "Binance_Spot": ["binance", "binance spot"],
            "Robinhood": ["robinhood"],
            "IBKR": ["ibkr", "interactive broker", "interactive brokers"]
        }
        
        for broker_name, patterns in broker_patterns.items():
            for pattern in patterns:
                if pattern in query_lower:
                    detected.append(broker_name)
                    break
        
        return detected
    
    def filter_docs_by_broker(self, docs, broker_filter):
        """
        Filter documents by broker name.
        
        Args:
            docs: List of documents
            broker_filter: Broker name to filter by
            
        Returns:
            Filtered list of documents
        """
        if not broker_filter:
            return docs
        
        filtered = [doc for doc in docs if doc.metadata.get("broker") == broker_filter]
        # If filtering resulted in no docs, return original (fallback)
        return filtered if filtered else docs
    
    def format_docs(self, docs, include_broker_info=True):
        """
        Format documents for context, optionally including broker information.
        
        Args:
            docs: List of documents
            include_broker_info: Whether to include broker name in formatted text
            
        Returns:
            Formatted context string
        """
        formatted_parts = []
        for doc in docs:
            broker = doc.metadata.get("broker", "Unknown")
            content = doc.page_content
            
            if include_broker_info:
                formatted_parts.append(f"[Broker: {broker}]\n{content}")
            else:
                formatted_parts.append(content)
        
        return "\n\n".join(formatted_parts)

    def clean_output(self, text):
        # Remove any Markdown block markers to keep it clean
        return text.strip()

    def generate_solution(self, user_query, broker_filter=None):
        """
        Generate a solution based on user query with optional broker filtering.
        
        Args:
            user_query: User's question/request
            broker_filter: Optional broker name to filter results (e.g., "Binance_Spot", "Robinhood", "IBKR")
            
        Returns:
            Generated solution/response
        """
        # 1. Detect broker from query if not explicitly provided
        if not broker_filter:
            detected_brokers = self.detect_broker_from_query(user_query)
            if len(detected_brokers) == 1:
                broker_filter = detected_brokers[0]
                print(f"🔍 [Detected] Broker: {broker_filter}")
            elif len(detected_brokers) > 1:
                print(f"🔍 [Detected] Multiple brokers mentioned: {', '.join(detected_brokers)}")
        
        # 2. Retrieve Data
        docs = self.retriever.invoke(user_query)
        
        # 3. Filter by broker if specified
        if broker_filter:
            docs = self.filter_docs_by_broker(docs, broker_filter)
            if not docs:
                # Fallback: try without filter if filtered results are empty
                docs = self.retriever.invoke(user_query)
        
        # 4. Format context with broker information
        context_text = self.format_docs(docs, include_broker_info=True)
        
        # 5. Determine which brokers are in the context
        context_brokers = list(set([doc.metadata.get("broker", "Unknown") for doc in docs]))
        broker_context = ", ".join(context_brokers) if context_brokers else "Multiple brokers"
        
        # 6. Build Prompt
        full_prompt = f"""
        You are an expert Python Developer for trading APIs. You have access to documentation from multiple brokers: Binance, Robinhood, and Interactive Brokers (IBKR).

        CONTEXT FROM DOCUMENTATION ({broker_context}):
        {context_text}

        USER REQUEST: {user_query}

        INSTRUCTIONS:
        1. First, identify which broker(s) the documentation is from based on the [Broker: ...] tags.
        2. Explain briefly (1-2 sentences) how the code works for the specific broker(s).
        3. Then, provide the Python Code block that matches the broker's API structure.
        4. If the context contains information from multiple brokers, clearly indicate which broker each code example is for.
        5. Ignore the Context if it is irrelevant (like changelogs/SBE) and write the standard implementation.
        6. Use appropriate libraries (e.g., 'websockets' for socket requests, 'requests' for REST APIs).
        7. Include proper error handling and authentication if applicable.

        RESPONSE:
        """

        try:
            messages = [
                {"role": "user", "content": full_prompt}
            ]

            response = self.client.chat_completion(
                messages=messages,
                model=self.model_id,
                max_tokens=2048,  # Increased for multi-broker responses
                temperature=0.1
            )

            return self.clean_output(response.choices[0].message.content)

        except Exception as e:
            return f"LLM Error: {str(e)}"


# --- CHAT LOOP ---
if __name__ == "__main__":
    agent = AgenticBroker()

    print("\n" + "=" * 50)
    print("🤖 AGENT ONLINE (Multi-Broker Mode)")
    print("   Supported: Binance, Robinhood, IBKR")
    print("=" * 50)

    while True:
        try:
            user_input = input("\n👤 YOU: ").strip()
            if not user_input: continue
            if user_input.lower() in ["exit", "quit"]: break

            print("⏳ Coding...")
            response = agent.generate_solution(user_input)

            print("\n🤖 AGENT:")
            print("-" * 20)
            print(response)
            print("-" * 50)

        except KeyboardInterrupt:
            break