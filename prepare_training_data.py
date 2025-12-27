"""
Prepare training data for fine-tuning the embedding model.
Generates query-document pairs from broker documentation.
"""
import json
import os
import re
import random
from typing import List, Dict


def extract_queries_from_content(content: str, broker: str) -> List[str]:
    """
    Generate potential queries from documentation content.
    """
    queries = []
    
    # Extract API endpoints and methods
    api_patterns = [
        r'GET\s+([^\s]+)',
        r'POST\s+([^\s]+)',
        r'PUT\s+([^\s]+)',
        r'DELETE\s+([^\s]+)',
        r'endpoint[:\s]+([^\n]+)',
        r'API[:\s]+([^\n]+)',
    ]
    
    for pattern in api_patterns:
        matches = re.findall(pattern, content, re.IGNORECASE)
        for match in matches:
            if match.strip():
                queries.append(f"How to use {match.strip()} in {broker}?")
    
    # Extract function/method names
    func_patterns = [
        r'def\s+(\w+)',
        r'function\s+(\w+)',
        r'\.(\w+)\(',
    ]
    
    for pattern in func_patterns:
        matches = re.findall(pattern, content)
        for match in matches:
            if len(match) > 3:  # Filter out short matches
                queries.append(f"How does {match} work in {broker}?")
    
    # Generate queries from headers
    headers = re.findall(r'^#+\s+(.+)$', content, re.MULTILINE)
    for header in headers[:3]:  # Limit to first 3 headers
        if len(header) > 10:
            queries.append(f"Explain {header.lower()} in {broker}")
    
    # Generate generic queries based on content keywords
    keywords = ['order', 'trade', 'price', 'balance', 'account', 'auth', 'websocket', 'api']
    content_lower = content.lower()
    for keyword in keywords:
        if keyword in content_lower:
            queries.append(f"How to {keyword} using {broker} API?")
    
    return list(set(queries))[:5]  # Return unique queries, max 5 per document


def prepare_training_data(data_dir: str = "data", output_file: str = "training_data.jsonl"):
    """
    Prepare training data in format suitable for embedding model fine-tuning.
    Format: {"query": "...", "positive": "...", "negative": "..."}
    """
    training_pairs = []
    
    # Load all broker documentation files
    json_files = [
        os.path.join(data_dir, "Binance_Spot_processed.json"),
        os.path.join(data_dir, "Robinhood_processed.json"),
        os.path.join(data_dir, "IBKR_processed.json")
    ]
    
    all_documents = []
    for json_file in json_files:
        if os.path.exists(json_file):
            print(f"📂 Loading {json_file}...")
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                all_documents.extend(data)
                print(f"   ✅ Loaded {len(data)} documents")
    
    print(f"\n📊 Total documents: {len(all_documents)}")
    
    # Generate query-document pairs
    print("\n🔄 Generating training pairs...")
    for i, doc in enumerate(all_documents):
        if i % 100 == 0:
            print(f"   Processing document {i+1}/{len(all_documents)}")
        
        content = doc.get("content", "")
        broker = doc.get("broker", "Unknown")
        
        if len(content) < 50:  # Skip very short documents
            continue
        
        # Generate queries for this document
        queries = extract_queries_from_content(content, broker)
        
        for query in queries:
            # Find positive document (the current one)
            positive = content[:500]  # Use first 500 chars as positive
            
            # Find negative document (random different document)
            negative_doc = random.choice(all_documents)
            while negative_doc["id"] == doc["id"]:
                negative_doc = random.choice(all_documents)
            negative = negative_doc.get("content", "")[:500]
            
            training_pairs.append({
                "query": query,
                "positive": positive,
                "negative": negative
            })
    
    # Save training data
    output_path = os.path.join("training", output_file)
    os.makedirs("training", exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for pair in training_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    
    print(f"\n✅ Saved {len(training_pairs)} training pairs to {output_path}")
    return output_path


if __name__ == "__main__":
    prepare_training_data()
