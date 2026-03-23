<div align="center">

# 🤖 Broker-AI-Agent

### AI-Powered Coding Assistant for Multi-Broker Trading APIs

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Qwen](https://img.shields.io/badge/LLM-Qwen_2.5--72B-7B2D8B?style=for-the-badge)](https://huggingface.co/Qwen)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-F97316?style=for-the-badge)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

*Ask in plain English. Get production-ready Python trading code — instantly.*

**Supports Binance Spot · Robinhood · Interactive Brokers (IBKR)**

**[📝 Report Bug](https://github.com/WajidShaik10/Broker-AI-Agent/issues) · [✨ Request Feature](https://github.com/WajidShaik10/Broker-AI-Agent/issues)**

</div>

---

## 🧠 What is Broker-AI-Agent?

Broker-AI-Agent is an intelligent coding assistant that automatically generates **broker-specific Python code** for trading APIs. Powered by **RAG (Retrieval-Augmented Generation)** and the **Qwen 2.5-72B** language model, it retrieves official broker documentation from a vector database and writes accurate, ready-to-run trading scripts on demand.

No more reading through pages of API docs — just ask and get code.

---

## ✨ Features

- **🔍 RAG-Powered Code Generation** — Retrieves real documentation from ChromaDB before generating code, ensuring accuracy
- **🏦 Multi-Broker Support** — One assistant for Binance Spot, Robinhood, and Interactive Brokers (IBKR)
- **🎯 Automatic Broker Detection** — Detects which broker you're asking about from your query (no need to specify)
- **🔎 Broker Filter** — Optionally filter responses to a single broker via sidebar selector
- **💬 Conversational Chat UI** — Clean Streamlit interface with persistent chat history
- **🧬 Fine-Tuned Embeddings** — Uses BAAI/BGE-M3 embeddings, fine-tuned on broker documentation for precision retrieval
- **🌐 Web Scraping Pipeline** — Built-in scraper to pull and update broker docs into the vector store
- **⚡ Fast Inference** — Qwen 2.5-72B via Hugging Face Inference API — no local GPU required

---

## 🏦 Supported Brokers

| Broker | API Type | Capabilities |
|--------|----------|--------------|
| **Binance Spot** | REST & WebSocket | Order placement, live prices, account management, trade history |
| **Robinhood** | REST | Authentication, stock/crypto orders, quotes, portfolio data |
| **Interactive Brokers (IBKR)** | TWS API & Web API | Order routing, account data, market data, options trading |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **UI Framework** | Streamlit |
| **LLM** | Qwen 2.5-72B-Instruct (via HuggingFace) |
| **Vector Database** | ChromaDB |
| **Embeddings** | BAAI/BGE-M3 (fine-tuned) |
| **RAG Framework** | LangChain |
| **Doc Scraping** | crawl4ai |
| **Fine-Tuning** | PEFT / LoRA (transformers) |
| **Language** | Python 3.10+ |

---

## 🏗️ Architecture

```
User Query
     │
     ▼
Streamlit UI (app.py)
     │
     ▼
AgenticBroker (agent_system.py)
     │
     ├── 1. Broker Detection
     │        └── Parses query for broker keywords (Binance / Robinhood / IBKR)
     │
     ├── 2. Vector Retrieval
     │        └── ChromaDB ← BAAI/BGE-M3 embeddings
     │              └── Official broker API docs (scraped & indexed)
     │
     ├── 3. Context Filtering
     │        └── Filter docs by detected/selected broker
     │
     └── 4. Code Generation
              └── Qwen 2.5-72B-Instruct
                    └── Structured prompt: context + query → Python code
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Hugging Face API Token](https://huggingface.co/settings/tokens) (free tier available)

### 1. Clone the Repository

```bash
git clone https://github.com/WajidShaik10/Broker-AI-Agent.git
cd Broker-AI-Agent
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file or set the environment variable:

```env
HUGGINGFACE_API_TOKEN=your_huggingface_token_here
```

### 4. Build the Vector Database

Scrape and ingest broker documentation into ChromaDB:

```bash
python scraper_pipeline.py
```

### 5. Run the App

```bash
streamlit run app.py
```

Open your browser at [http://localhost:8501](http://localhost:8501)

---

## 💡 Example Queries

```
"Write a Python script to get the BTC/USDT price from Binance"
"How do I place a market order using the Robinhood API?"
"Show me how to authenticate with Interactive Brokers TWS API"
"Compare WebSocket implementations across Binance and IBKR"
"Write a script to fetch my open orders from Binance Spot"
"Get account balance using the Robinhood API"
```

---

## 📁 Project Structure

```
Broker-AI-Agent/
├── app.py                    # Streamlit chat UI
├── agent_system.py           # Core RAG agent (Qwen LLM + ChromaDB)
├── scraper_pipeline.py       # Broker doc scraping & ingestion pipeline
├── vector_store.py           # ChromaDB vector store management
├── finetune_embedding.py     # Fine-tune BGE-M3 embeddings on broker docs
├── prepare_training_data.py  # Prepare training data for fine-tuning
├── check_dependencies.py     # Verify all dependencies are installed
├── debug_scraper.py          # Debug scraping pipeline
├── test.py                   # Unit tests
├── requirements.txt          # Python dependencies
└── LICENSE                   # MIT License
```

---

## 🔮 Roadmap

- [ ] 🔴 Live trade execution via broker APIs
- [ ] 📊 Strategy backtesting integration
- [ ] 🔔 Real-time price alerts
- [ ] 📦 Add Alpaca, Coinbase, and Kraken broker support
- [ ] 🌐 Hosted demo on Hugging Face Spaces
- [ ] 🔐 Secure API key management
- [ ] 📄 Export generated code as downloadable files

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/NewBroker`)
3. Commit your changes (`git commit -m 'Add support for Alpaca API'`)
4. Push to the branch (`git push origin feature/NewBroker`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

<div align="center">

**Made with ❤️ by [Wajid Shaik](https://github.com/WajidShaik10)**

⭐ Star this repo if it saves you time writing trading code!

[![GitHub stars](https://img.shields.io/github/stars/WajidShaik10/Broker-AI-Agent?style=social)](https://github.com/WajidShaik10/Broker-AI-Agent/stargazers)

</div>
