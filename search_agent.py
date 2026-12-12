"""A terminal chat assistant that searches the web when a question needs it.

For every message you type:
  1. A helper model decides whether the message needs a web search.
  2. If it does, the program:
       - asks the helper model to write a short search query,
       - searches the web (see "Web search" below for how),
       - asks the helper model which result looks best,
       - downloads that page and asks the helper model whether it answers
         the question (trying the next-best page if it doesn't).
  3. The assistant model answers, using the page text if one was found.

The prompts for every step live in sys_msgs.py.
"""

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import trafilatura
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

import sys_msgs


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODEL = 'nvidia/nemotron-3-ultra-550b-a55b'

MAX_RESULTS = 10          # how many search results to collect
MAX_PAGES_TO_TRY = 3      # how many pages to check before giving up
MAX_PAGE_CHARS = 12_000   # longer page text is cut off at this length
HTTP_TIMEOUT = 10         # seconds to wait for a website to respond

# Free search engines to try, in order, when no BRAVE_API_KEY is set.
# Engines that fail are skipped for ENGINE_COOLDOWN seconds, so one that is
# rate-limiting us gets a rest instead of being hit again straight away.
FREE_ENGINES = ['google', 'duckduckgo', 'bing', 'brave', 'yahoo', 'mojeek']
ENGINE_COOLDOWN = 300

# Some sites block requests that don't look like they come from a browser.
BROWSER_USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
    'AppleWebKit/537.36 (KHTML, like Gecko) '
    'Chrome/124.0.0.0 Safari/537.36'
)


# ---------------------------------------------------------------------------
# Models and HTTP session
# ---------------------------------------------------------------------------

# API keys are read from a .env file next to this script (git ignores it),
# or from environment variables. The .env file looks like:
#     NVIDIA_API_KEY=nvapi-...
#     BRAVE_API_KEY=...        (optional)
ENV_FILE = Path(__file__).parent / '.env'
load_dotenv(ENV_FILE)

# Check for the key before creating the models, so a missing key gives one clear message.
if not os.environ.get('NVIDIA_API_KEY'):
    sys.exit(
        f'NVIDIA_API_KEY is not set.\n'
        f'Create the file {ENV_FILE} containing this line:\n'
        f'    NVIDIA_API_KEY=nvapi-...\n'
        f'then start the program again.'
    )

# Writes the answers you see. Thinking is on: slower, but better answers.
assistant_model = ChatNVIDIA(
    model=MODEL,
    temperature=1,
    top_p=0.95,
    max_completion_tokens=16384,
).with_thinking_mode(enabled=True)

# Handles the short questions inside the search steps (yes/no, pick a
# number, write a query). Thinking is off because these need speed, not depth.
helper_model = ChatNVIDIA(
    model=MODEL,
    temperature=0.1,
    max_completion_tokens=256,
).with_thinking_mode(enabled=False)

# One shared session reuses connections, which makes repeated requests faster.
http = requests.Session()
http.headers['User-Agent'] = BROWSER_USER_AGENT


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

THINK_TAGS = re.compile(r'<think>.*?</think>', re.DOTALL)


def remove_thinking(text):
    """Drop any <think>...</think> reasoning the model included in its reply."""
    return THINK_TAGS.sub('', text).strip()


def ask_helper(instructions, message):
    """Send one message to the helper model and return its reply as text."""
    reply = helper_model.invoke([
        {'role': 'system', 'content': instructions},
        {'role': 'user', 'content': message},
    ])
    return remove_thinking(reply.content)


def means_yes(reply):
    """True if the reply starts with 'True' (ignoring quotes, dots and case)."""
    return reply.strip().strip('"\'.').lower().startswith('true')


def read_index(reply):
    """Get the number from a reply like {"best_index": 3, ...} or just "3".

    Returns None if the reply doesn't contain a usable number.
    """
    json_match = re.search(r'\{.*\}', reply, re.DOTALL)
    try:
        if json_match:
            return int(json.loads(json_match.group(0))['best_index'])
        return int(reply)
    except (ValueError, KeyError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------

# How searching works, most reliable first:
#   1. If BRAVE_API_KEY is set, use the official Brave Search API. It has a
#      real quota (free tier available) and doesn't get bot-blocked.
#   2. Otherwise, try the free engines in FREE_ENGINES one by one until one
#      returns results, skipping any that failed recently.
#   3. Either way, remember results so the same query is never searched twice.

class SearchError(Exception):
    """Raised when no search option could return results."""


search_cache = {}       # query -> results
engine_resting = {}     # engine name -> time it can be tried again


def search_web_results(query):
    """Return a list of {title, link, snippet} results for the query.

    Raises SearchError if every search option fails.
    """
    if query in search_cache:
        return search_cache[query]

    if os.environ.get('BRAVE_API_KEY'):
        results = search_brave_api(query)
    else:
        results = search_free_engines(query)

    search_cache[query] = results
    return results


def search_brave_api(query):
    """Search with the official Brave Search API (needs BRAVE_API_KEY)."""
    try:
        response = http.get(
            'https://api.search.brave.com/res/v1/web/search',
            params={'q': query, 'count': MAX_RESULTS},
            headers={'X-Subscription-Token': os.environ['BRAVE_API_KEY'],
                     'Accept': 'application/json'},
            timeout=HTTP_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise SearchError(f'Brave Search API failed: {error}') from error

    return [
        {'title': item.get('title', ''),
         'link': item['url'],
         'snippet': item.get('description') or 'No description available'}
        for item in response.json().get('web', {}).get('results', [])
    ]


def search_free_engines(query):
    """Try each free engine in turn and return the first useful results."""
    for engine in FREE_ENGINES:
        if time.time() < engine_resting.get(engine, 0):
            continue  # this engine failed recently; give it a rest

        try:
            raw_results = DDGS(timeout=HTTP_TIMEOUT).text(
                query, max_results=MAX_RESULTS, backend=engine)
        except Exception:
            raw_results = []

        # Some engines return redirect links that can't be opened; drop them.
        results = [
            {'title': item.get('title', ''),
             'link': item['href'],
             'snippet': item.get('body') or 'No description available'}
            for item in raw_results
            if item.get('href', '').startswith(('http://', 'https://'))
        ]
        if results:
            print(f'SEARCHED WITH: {engine}')
            return results

        print(f'{engine} gave no usable results; resting it for {ENGINE_COOLDOWN}s')
        engine_resting[engine] = time.time() + ENGINE_COOLDOWN

    raise SearchError('every search engine failed or is resting')


# ---------------------------------------------------------------------------
# Reading web pages
# ---------------------------------------------------------------------------

def download_page_text(url):
    """Download a web page and return its main text, or None if that fails."""
    try:
        response = http.get(url, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        text = trafilatura.extract(response.text, include_formatting=True, include_links=True)
    except Exception:
        return None

    if text and len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + '\n[...truncated]'
    return text


def format_results(results):
    """Turn search results into a numbered list (starting at 0) for the model."""
    return '\n'.join(
        f'{number}. {result["title"]}\n   URL: {result["link"]}\n   {result["snippet"]}'
        for number, result in enumerate(results)
    )


# ---------------------------------------------------------------------------
# Search steps (each one asks the helper model a single question)
# ---------------------------------------------------------------------------

def needs_search(question):
    """Ask whether the question needs a web search to be answered well."""
    reply = ask_helper(sys_msgs.search_or_not_agent, question)
    print(f'NEEDS SEARCH: {reply}')
    return means_yes(reply)


def write_search_query(question):
    """Ask for a short search query. Returns '' if the model gave nothing."""
    reply = ask_helper(sys_msgs.query_msg, f'CREATE A SEARCH QUERY FOR THIS PROMPT:\n{question}')
    first_line = reply.splitlines()[0] if reply else ''
    return first_line.strip().strip('"\'')


def pick_best_result(results, question, query):
    """Ask which search result to open first. Returns its position in the list."""
    message = (
        f'RESULTS:\n{format_results(results)}\n\n'
        f'USER_PROMPT: {question}\n'
        f'SEARCH_QUERY: {query}'
    )
    for _attempt in range(2):  # one retry if the reply can't be understood
        index = read_index(ask_helper(sys_msgs.best_search_msg, message))
        if index is not None and 0 <= index < len(results):
            return index
    return 0  # fall back to the top result


def page_answers_question(page_text, question, query):
    """Ask whether the page text contains what's needed to answer the question."""
    message = (
        f'PAGE_TEXT: {page_text}\n'
        f'USER_PROMPT: {question}\n'
        f'SEARCH_QUERY: {query}'
    )
    return means_yes(ask_helper(sys_msgs.contains_data_msg, message))


def search_web(question):
    """Run every search step. Returns useful page text, or None if none was found."""
    query = write_search_query(question)
    print(f'SEARCH QUERY: {query}')
    if not query:
        return None

    try:
        results = search_web_results(query)
    except SearchError as error:
        print(f'SEARCH FAILED: {error}')
        return None
    if not results:
        return None

    # Start downloading every result page in the background now. By the time
    # the model has picked a result, its page is usually already downloaded.
    pool = ThreadPoolExecutor(max_workers=len(results))
    downloads = [pool.submit(download_page_text, result['link']) for result in results]
    try:
        for _ in range(min(MAX_PAGES_TO_TRY, len(results))):
            best = pick_best_result(results, question, query)
            # Take the chosen result out of both lists, so a retry picks a different one.
            result = results.pop(best)
            download = downloads.pop(best)

            print(f'CHECKING: {result["link"]}')
            page_text = download.result()
            if page_text and page_answers_question(page_text, question, query):
                return page_text
    finally:
        # Stop any downloads we no longer need instead of waiting for them.
        pool.shutdown(wait=False, cancel_futures=True)

    return None


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def add_search_results(question):
    """Search the web and return the message the assistant should receive."""
    page_text = search_web(question)
    if page_text:
        return f'SEARCH RESULT: {page_text}\n\nUSER PROMPT: {question}'
    return f'USER PROMPT:\n{question}\n\nFAILED SEARCH:\n{sys_msgs.search_failed_msg}'


def stream_answer(conversation):
    """Print the assistant's answer as it arrives and return the full text."""
    print('ASSISTANT:')
    parts = []
    for chunk in assistant_model.stream(conversation):
        print(chunk.content, end='', flush=True)
        parts.append(chunk.content)
    print('\n')
    # Keep reasoning out of the history so it isn't re-sent on every turn.
    return remove_thinking(''.join(parts))


def main():
    conversation = [sys_msgs.assistant_msg]
    while True:
        question = input('USER\n')

        message = question
        if needs_search(question):
            message = add_search_results(question)

        conversation.append({'role': 'user', 'content': message})
        answer = stream_answer(conversation)
        conversation.append({'role': 'assistant', 'content': answer})


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\n\nGoodbye.')
