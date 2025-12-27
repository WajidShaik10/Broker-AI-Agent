import json
import os
import shutil
import warnings

# Suppress warnings to keep output clean
warnings.filterwarnings("ignore")

# --- ROBUST IMPORT SECTION ---
# This handles different versions of LangChain libraries automatically
try:
    from langchain_chroma import Chroma
except ImportError:
    # Fallback for older setups
    from langchain_community.vectorstores import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_core.documents import Document


class VectorDBManager:
    def __init__(self, db_path="./chroma_db"):
        self.db_path = db_path

        print("📥 [Init] Loading Qwen3-embedding-0.6B Embedding Model...")
        # We use Qwen3-embedding-0.6B
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="Qwen/Qwen3-embedding-0.6B",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        self.vector_db = None

    def create_database(self, json_file_path):
        """
        Reads the JSON deliverable and creates a persistent Vector DB.
        """
        # A. Clean Start
        if os.path.exists(self.db_path):
            try:
                shutil.rmtree(self.db_path)
                print(f"🧹 [Cleanup] Removed old database at {self.db_path}")
            except PermissionError:
                print("⚠️ [Warning] Could not delete old DB (file in use). Continuing...")

        # B. Load Data
        if not os.path.exists(json_file_path):
            print(f"❌ [Error] File not found: {json_file_path}")
            return

        print(f"📂 [Loader] Reading {json_file_path}...")
        with open(json_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # C. Convert to Documents
        documents = []
        for entry in data:
            doc = Document(
                page_content=entry["content"],
                metadata=entry["metadata"]
            )
            documents.append(doc)

        print(f"🧩 [Processing] Preparing {len(documents)} documents for embedding...")

        # D. Embed & Store
        print("\n⏳ [Embedding] Creating Vectors... (This involves downloading the embedding model, please wait)")
        self.vector_db = Chroma.from_documents(
            documents=documents,
            embedding=self.embedding_model,
            persist_directory=self.db_path,
            collection_name="binance_docs"
        )
        print(f"✅ [Success] Database saved to {self.db_path}")

    def test_query(self, query_text):
        if not self.vector_db:
            self.vector_db = Chroma(
                persist_directory=self.db_path,
                embedding_function=self.embedding_model,
                collection_name="binance_docs"
            )

        print(f"\n🔎 [Query] '{query_text}'")
        results = self.vector_db.similarity_search(query_text, k=2)

        for i, res in enumerate(results):
            print(f"   Result {i + 1} (Source: {res.metadata.get('Endpoint', 'Unknown')}):")
            print(f"   {res.page_content[:200]}...\n")


# --- MAIN ---
if __name__ == "__main__":
    # Ensure this matches your actual folder name
    json_path = os.path.join("data", "Binance_Spot_processed.json")

    rag_system = VectorDBManager()
    rag_system.create_database(json_path)
    rag_system.test_query("How do I place a new limit order?")