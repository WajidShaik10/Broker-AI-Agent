import asyncio
import nest_asyncio
import os
from crawl4ai import AsyncWebCrawler

nest_asyncio.apply()


async def debug_binance():
    # 1. Use a specific endpoint anchor to ensure the page jumps to content
    url = "https://binance-docs.github.io/apidocs/spot/en/"

    print(f"🕵️ DEBUG MODE: Scraping {url}")
    print("⏳ Waiting for JavaScript to render (this may take 10-20 seconds)...")

    # 2. Configure Crawler with 'magic=True' to handle complex JS
    async with AsyncWebCrawler(verbose=True) as crawler:
        result = await crawler.arun(
            url=url,
            bypass_cache=True,
            magic=True,  # Handle dynamic JS rendering better
            # minimal_word_count is deprecated in some versions,
            # but let's remove the threshold to be safe
            word_count_threshold=1
        )

        print("\n" + "=" * 50)

        if result.success:
            print(f"✅ SUCCESS! Retrieved {len(result.markdown)} characters.")

            # 3. Save the RAW output to inspect it
            debug_file = "debug_raw.md"
            with open(debug_file, "w", encoding="utf-8") as f:
                f.write(result.markdown)

            print(f"💾 Saved raw dump to: {os.path.abspath(debug_file)}")
            print("👇 FIRST 500 CHARACTERS PREVIEW:")
            print(result.markdown[:500])
        else:
            print(f"❌ FAILED. Error Message:")
            print(result.error_message)

        print("=" * 50)


if __name__ == "__main__":
    asyncio.run(debug_binance())