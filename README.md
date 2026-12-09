# Web Search Assistant

A terminal-based AI assistant built with Python and [Ollama](https://ollama.com/). It uses the local `qwen3:8b` model to decide whether a question needs current information. For questions that need a search, it queries DuckDuckGo, selects and scrapes a result, checks whether the page contains useful information, and passes that context to the assistant.

## Requirements

- Python installed on your computer
- Ollama installed and running
- The `qwen3:8b` model available in Ollama
- Internet access for DuckDuckGo search and web page retrieval

## Setup

Open a terminal in the project directory and create a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the Python dependencies and download the model:

```powershell
python -m pip install -r requirements.txt
ollama pull qwen3:8b
```

Make sure the Ollama service is running before starting the assistant. If it is not already running, start it in another terminal with:

```powershell
ollama serve
```

## Run

```powershell
python search_agent.py
```

Enter a question when prompted with `USER`. The assistant prints its response and then waits for another question. Press `Ctrl+C` to exit.

## How it works

1. The model classifies the latest question as requiring web search or not.
2. If a search is needed, the model creates a short search query.
3. The program requests DuckDuckGo's HTML search page and collects up to ten results.
4. The model chooses a result, and Trafilatura extracts its page text.
5. The model checks whether the extracted text can answer the question. If not, the program tries another result.
6. The assistant receives the question and any accepted search context, then streams its response to the terminal.

Prompt instructions for these steps and the assistant are defined in [`sys_msgs.py`](sys_msgs.py). The model name is currently set to `qwen3:8b` in [`search_agent.py`](search_agent.py).

## Notes and limitations

- Search uses DuckDuckGo's HTML page, which may change or restrict automated requests.
- The assistant depends on the retrieved page being accessible and having extractable text. If no useful page is found, it reports that the search did not provide reliable context.
- Search context is provided to the assistant as text; the program does not currently display source links in the final answer.
- Conversation history exists only while the program is running and is not saved between runs.
- The model name is hard-coded. To use another Ollama model, update the `model` value in `search_agent.py` and download that model with `ollama pull <model-name>`.
