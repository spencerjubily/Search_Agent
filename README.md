# Web Search Assistant

A terminal-based AI assistant built with Python and NVIDIA's hosted models (through `langchain-nvidia-ai-endpoints`). It uses the `nvidia/nemotron-3-ultra-550b-a55b` model to decide whether a question needs current information. For questions that need a search, it queries DuckDuckGo, selects and scrapes a result, checks whether the page contains useful information, and passes that context to the assistant.

## Requirements

- Python installed on your computer
- Optional: a Brave Search API key for reliable search
- An NVIDIA API key from [build.nvidia.com](https://build.nvidia.com/)
- Internet access for DuckDuckGo search and web page retrieval

## Setup

Open a terminal in the project directory and create a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Copy the example settings file and put your keys in it:

```powershell
Copy-Item .env.example .env
```

Then edit `.env` and set `NVIDIA_API_KEY` to your key. The `.env` file is ignored by git, so your keys are never committed.

Optional but recommended: free search engines rate-limit automated searches quickly. For reliable search, get a free [Brave Search API](https://brave.com/search/api/) key and set `BRAVE_API_KEY` in `.env` too.

Without it, the program rotates through free engines (Google, DuckDuckGo, Bing, Brave, Yahoo, Mojeek) using the `ddgs` library and rests any engine that fails for 5 minutes.

## Run

```powershell
python search_agent.py
```

Enter a question when prompted with `USER`. The assistant prints its response and then waits for another question. Press `Ctrl+C` to exit.

## How it works

1. The model classifies the latest question as requiring web search or not.
2. If a search is needed, the model creates a short search query.
3. The program searches the web (Brave Search API if a key is set, otherwise free engines in turn) and collects up to ten results. Repeated queries are answered from a cache.
4. The model chooses a result, and Trafilatura extracts its page text.
5. The model checks whether the extracted text can answer the question. If not, the program tries another result.
6. The assistant receives the question and any accepted search context, then streams its response to the terminal.

Prompt instructions for these steps and the assistant are defined in [`sys_msgs.py`](sys_msgs.py). The model name and limits (number of results, pages to try, timeouts) are in the Settings section at the top of [`search_agent.py`](search_agent.py).

## Notes and limitations

- Free search engines block or rate-limit automated requests, sometimes after only a few searches. Set `BRAVE_API_KEY` to avoid this.
- The assistant depends on the retrieved page being accessible and having extractable text. If no useful page is found, it reports that the search did not provide reliable context.
- Search context is provided to the assistant as text; the program does not currently display source links in the final answer.
- Conversation history exists only while the program is running and is not saved between runs.
- To use another NVIDIA model, change `MODEL` in the Settings section of `search_agent.py`.
