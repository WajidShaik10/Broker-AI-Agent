"""Quick script to check if dependencies are installed"""
import sys

packages = {
    "streamlit": "streamlit",
    "huggingface_hub": "huggingface_hub", 
    "crawl4ai": "crawl4ai",
    "nest_asyncio": "nest_asyncio",
    "langchain": "langchain",
    "langchain_chroma": "langchain_chroma",
    "langchain_huggingface": "langchain_huggingface",
    "langchain_core": "langchain_core",
    "langchain_text_splitters": "langchain_text_splitters",
    "chromadb": "chromadb",
    "git": "git",
    "requests": "requests"
}

print("=" * 60)
print("DEPENDENCY CHECK")
print("=" * 60)

missing = []
for name, module in packages.items():
    try:
        __import__(module)
        print(f"✓ {name}")
    except ImportError:
        print(f"✗ {name} - MISSING")
        missing.append(name)

print("=" * 60)
if missing:
    print(f"\n❌ {len(missing)} package(s) missing:")
    for pkg in missing:
        print(f"   - {pkg}")
    print("\nRun: pip install -r requirements.txt")
    sys.exit(1)
else:
    print("\n✅ All dependencies installed!")
    sys.exit(0)