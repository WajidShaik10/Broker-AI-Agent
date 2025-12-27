import asyncio
import nest_asyncio
import json
import os
import shutil
import glob
from datetime import datetime
from pathlib import Path

# Import scraping & processing tools
from crawl4ai import AsyncWebCrawler
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

# Try to import gitpython for GitHub repo cloning
try:
    import git
    GIT_AVAILABLE = True
except ImportError:
    GIT_AVAILABLE = False
    print("⚠️ [Warning] GitPython not installed. Install with: pip install gitpython")

# 1. Patch for Windows/PyCharm
nest_asyncio.apply()


class ScraperPipeline:
    def __init__(self):
        # Define output folder
        self.output_dir = os.path.join(os.getcwd(), "data")
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Define temp folder for cloned repos
        self.temp_dir = os.path.join(os.getcwd(), "temp_repos")
        os.makedirs(self.temp_dir, exist_ok=True)

    def clone_github_repo(self, repo_url, broker_name):
        """
        Clone a GitHub repository and return the local path.
        
        Args:
            repo_url: GitHub repository URL (e.g., https://github.com/user/repo)
            broker_name: Name of the broker for folder naming
            
        Returns:
            Path to cloned repository or None if failed
        """
        if not GIT_AVAILABLE:
            print(f"❌ [Error] GitPython not available. Cannot clone {repo_url}")
            print("   Install with: pip install gitpython")
            return None
        
        try:
            repo_name = repo_url.split("/")[-1].replace(".git", "")
            clone_path = os.path.join(self.temp_dir, f"{broker_name}_{repo_name}")
            
            # Remove existing clone if it exists
            if os.path.exists(clone_path):
                print(f"🧹 [Cleanup] Removing existing clone at {clone_path}")
                shutil.rmtree(clone_path)
            
            print(f"📥 [GitHub] Cloning {repo_url}...")
            git.Repo.clone_from(repo_url, clone_path, depth=1)
            print(f"✅ [GitHub] Cloned to {clone_path}")
            return clone_path
        except Exception as e:
            print(f"❌ [Error] Failed to clone repository: {str(e)}")
            return None
    
    def process_markdown_files(self, repo_path, broker_name):
        """
        Process all markdown files in a repository and combine them.
        
        Args:
            repo_path: Path to cloned repository
            broker_name: Name of the broker
            
        Returns:
            Combined markdown text or None if failed
        """
        if not repo_path or not os.path.exists(repo_path):
            print(f"❌ [Error] Repository path does not exist: {repo_path}")
            return None
        
        print(f"📄 [Processor] Reading markdown files from {repo_path}...")
        
        # Find all markdown files
        md_files = []
        for root, dirs, files in os.walk(repo_path):
            # Skip hidden directories and common non-doc folders
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['node_modules', '__pycache__']]
            
            for file in files:
                if file.endswith('.md'):
                    md_files.append(os.path.join(root, file))
        
        if not md_files:
            print(f"⚠️ [Warning] No markdown files found in {repo_path}")
            return None
        
        print(f"📚 [Processor] Found {len(md_files)} markdown files")
        
        # Combine all markdown files
        combined_content = []
        for md_file in sorted(md_files):
            try:
                with open(md_file, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    # Add file path as header for context
                    rel_path = os.path.relpath(md_file, repo_path)
                    combined_content.append(f"\n\n# File: {rel_path}\n\n{content}")
            except Exception as e:
                print(f"⚠️ [Warning] Could not read {md_file}: {str(e)}")
        
        combined_text = "\n".join(combined_content)
        print(f"✅ [Processor] Combined {len(md_files)} files into {len(combined_text)} characters")
        return combined_text

    async def run_scraper(self, url, broker_name, source_type="web"):
        """
        Run scraper for a given URL or GitHub repository.
        
        Args:
            url: URL to scrape (web) or GitHub repo URL (github)
            broker_name: Name of the broker
            source_type: "web" for web scraping or "github" for GitHub repo
            
        Returns:
            Markdown text or None if failed
        """
        if source_type == "github":
            # Clone and process GitHub repository
            repo_path = self.clone_github_repo(url, broker_name)
            if repo_path:
                markdown_text = self.process_markdown_files(repo_path, broker_name)
                return markdown_text
            return None
        else:
            # Web scraping (existing functionality)
            print(f"🚀 [Scraper] Connecting to {broker_name}...")
            print("    (Using Debug Settings that worked previously...)")

            async with AsyncWebCrawler(verbose=True) as crawler:
                result = await crawler.arun(
                    url=url,
                    bypass_cache=True,
                    magic=True,  # This worked in your debug script
                    word_count_threshold=0,  # <--- IMPORTANT: Don't filter small blocks
                )

                if result.success:
                    print(f"✅ [Scraper] Downloaded {len(result.markdown)} characters.")
                    return result.markdown
                else:
                    print(f"❌ [Scraper] Error: {result.error_message}")
                    return None

    def process_and_structure(self, markdown_text, broker_name):
        print("⚙️  [Processor] Structuring data...")

        # A. Semantic Splitting (Headers)
        headers_to_split_on = [
            ("#", "Section"),
            ("##", "Category"),
            ("###", "Endpoint"),
        ]

        md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

        # Strip the first 500 chars if they are just navigation links (optional cleanup)
        clean_text = markdown_text
        if len(clean_text) > 500:
            clean_text = markdown_text[500:]

        header_splits = md_splitter.split_text(clean_text)

        # B. Safety Splitting
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=50
        )
        final_chunks = text_splitter.split_documents(header_splits)

        # C. Metadata Enrichment
        dataset = []
        for i, chunk in enumerate(final_chunks):
            has_code = "```" in chunk.page_content

            entry = {
                "id": f"{broker_name}_{i}",
                "broker": broker_name,
                "content": chunk.page_content,
                "metadata": chunk.metadata,
                "has_code": has_code,
                "timestamp": datetime.now().isoformat()
            }
            dataset.append(entry)

        return dataset

    def save_deliverable(self, dataset, broker_name):
        filename = f"{broker_name}_processed.json"
        filepath = os.path.join(self.output_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=4)

        print(f"💾 [Storage] JSON Saved: {filepath}")
        return filepath


async def process_broker(pipeline, url, broker_name, source_type="web"):
    """
    Process a single broker: scrape, structure, and save.
    
    Args:
        pipeline: ScraperPipeline instance
        url: URL or GitHub repo URL
        broker_name: Name of the broker
        source_type: "web" or "github"
        
    Returns:
        True if successful, False otherwise
    """
    print(f"\n{'='*60}")
    print(f"🔄 Processing: {broker_name}")
    print(f"{'='*60}")
    
    # 1. Scrape
    raw_md = await pipeline.run_scraper(url, broker_name, source_type=source_type)

    if raw_md and len(raw_md) > 100:
        # 2. Process
        data = pipeline.process_and_structure(raw_md, broker_name)

        # 3. Save
        if len(data) > 0:
            pipeline.save_deliverable(data, broker_name)

            # REPORT
            code_chunks = sum(1 for x in data if x['has_code'])
            print(f"\n📊 SUCCESS REPORT: {broker_name}")
            print(f"   Total Chunks: {len(data)}")
            print(f"   Code Samples: {code_chunks}")
            return True
        else:
            print(f"⚠️ [Warning] {broker_name}: Scrape worked, but no chunks were created. Check Splitter logic.")
            return False
    else:
        print(f"❌ [Error] {broker_name}: Scraper returned empty content (Length < 100).")
        return False


async def main():
    """
    Main function to process all three brokers:
    - Binance (web scraping)
    - Robinhood (GitHub repo)
    - IBKR (web scraping - API docs)
    """
    # Define all brokers to process
    brokers_config = [
        {
            "name": "Binance_Spot",
            "url": "https://binance-docs.github.io/apidocs/spot/en/",
            "source_type": "web"
        },
        {
            "name": "Robinhood",
            "url": "https://github.com/sanko/Robinhood",
            "source_type": "github"
        },
        {
            "name": "IBKR",
            "url": "https://www.interactivebrokers.com/campus/ibkr-api-page",
            "source_type": "web"
        }
    ]

    pipeline = ScraperPipeline()
    
    results = {}
    
    # Process each broker
    for broker_config in brokers_config:
        success = await process_broker(
            pipeline,
            broker_config["url"],
            broker_config["name"],
            source_type=broker_config["source_type"]
        )
        results[broker_config["name"]] = success
    
    # Final summary
    print("\n" + "=" * 60)
    print("📋 FINAL SUMMARY")
    print("=" * 60)
    for broker_name, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"   {broker_name}: {status}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())