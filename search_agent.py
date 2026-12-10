import json
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

import ollama
import requests
import trafilatura
from bs4 import BeautifulSoup

import sys_msgs

MODEL = 'qwen3:8b'
KEEP_ALIVE = '30m'          # keep the model loaded in memory between turns
MAX_RESULTS = 10            # search results to collect
MAX_ATTEMPTS = 4            # pages to try before giving up
MAX_PAGE_CHARS = 8000       # cap on page text sent to the LLM (prompt-processing cost scales with this)
HTTP_TIMEOUT = 10           # seconds

THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)

# One shared HTTP session: reuses TCP/TLS connections across search and page fetches.
session = requests.Session()
session.headers.update({
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/124.0.0.0 Safari/537.36'
    )
})

assistant_convo = [sys_msgs.assistant_msg]


def strip_think(text):
    """Remove qwen3 <think>...</think> reasoning blocks from model output."""
    return THINK_RE.sub('', text).strip()


def helper_chat(system, user):
    """Single-shot call for the pipeline's helper agents.

    think=False disables qwen3's reasoning phase. Reasoning is ~99% of the generated
    tokens on these short classification/extraction calls, so this is the biggest speedup.
    """
    response = ollama.chat(
        model=MODEL,
        messages=[
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ],
        think=False,
        keep_alive=KEEP_ALIVE,
    )
    return strip_think(response['message']['content'])


def is_true(answer):
    return answer.strip().strip('"\'.').lower().startswith('true')


def search_or_not():
    content = helper_chat(sys_msgs.search_or_not_agent, assistant_convo[-1]['content'])
    print(f'SEARCH OR NOT RESULT : {content}')
    return is_true(content)


def query_generator():
    query_msg = f'CREATE A SEARCH QUERY FOR THIS PROMPT : \n {assistant_convo[-1]["content"]}'
    query = helper_chat(sys_msgs.query_msg, query_msg)
    # Keep only the first line and drop surrounding quotes.
    query = query.splitlines()[0] if query else ''
    return query.strip().strip('"\'')


def resolve_ddg_link(href):
    """DuckDuckGo wraps results in //duckduckgo.com/l/?uddg=<real url>; unwrap it."""
    if href.startswith('//'):
        href = 'https:' + href
    parsed = urlparse(href)
    if parsed.netloc.endswith('duckduckgo.com') and parsed.path.startswith('/l/'):
        target = parse_qs(parsed.query).get('uddg')
        if target:
            return target[0]
    return href


def duckduckgo_search(query):
    response = session.get(
        'https://html.duckduckgo.com/html/',
        params={'q': query},  # properly URL-encoded
        timeout=HTTP_TIMEOUT,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')
    results = []
    for result in soup.select('div.result'):
        if 'result--ad' in result.get('class', []):
            continue
        title_tag = result.select_one('a.result__a')
        if not title_tag or not title_tag.get('href'):
            continue
        snippet_tag = result.select_one('.result__snippet')
        results.append({
            'title': title_tag.get_text(strip=True),
            'link': resolve_ddg_link(title_tag['href']),
            'snippet': snippet_tag.get_text(strip=True) if snippet_tag else 'No description available',
        })
        if len(results) >= MAX_RESULTS:
            break
    return results


def format_results(results):
    """Compact numbered list (0-based, matching the prompt) instead of a Python repr."""
    return '\n'.join(
        f'{i}. {r["title"]}\n   URL: {r["link"]}\n   {r["snippet"]}'
        for i, r in enumerate(results)
    )


def best_search_result(s_results, query):
    best_msg = (
        f'RESULTS:\n{format_results(s_results)}\n\n'
        f'USER_PROMPT: {assistant_convo[-1]["content"]}\n'
        f'SEARCH_QUERY: {query}'
    )
    for _ in range(2):
        try:
            content = helper_chat(sys_msgs.best_search_msg, best_msg)
        except ollama.ResponseError:
            continue
        match = re.search(r'\{.*\}', content, re.DOTALL)
        try:
            index = int(json.loads(match.group(0))['best_index']) if match else int(content)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if 0 <= index < len(s_results):
            return index
    return 0


def scrape_webpage(url):
    try:
        response = session.get(url, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        text = trafilatura.extract(response.text, include_formatting=True, include_links=True)
    except Exception:
        return None
    if text and len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + '\n[...truncated]'
    return text


def contains_data_needed(search_content, query):
    needed_prompt = (
        f'PAGE_TEXT: {search_content}\n'
        f'USER_PROMPT: {assistant_convo[-1]["content"]}\n'
        f'SEARCH_QUERY: {query}'
    )
    return is_true(helper_chat(sys_msgs.contains_data_msg, needed_prompt))


def ai_search():
    search_query = query_generator()
    print(f'SEARCH QUERY : {search_query}')
    if not search_query:
        return None

    try:
        search_results = duckduckgo_search(search_query)
    except requests.RequestException as e:
        print(f'SEARCH FAILED: {e}')
        return None
    if not search_results:
        return None

    # Download every candidate page in parallel while the LLM is busy choosing,
    # so the chosen page (and any fallbacks) are usually ready instantly.
    pool = ThreadPoolExecutor(max_workers=len(search_results))
    try:
        candidates = [
            (r, pool.submit(scrape_webpage, r['link'])) for r in search_results
        ]
        for _ in range(min(MAX_ATTEMPTS, len(candidates))):
            best = best_search_result([r for r, _ in candidates], search_query)
            result, future = candidates.pop(best)
            print(f'CHECKING : {result["link"]}')
            page_text = future.result()
            if page_text and contains_data_needed(page_text, search_query):
                return page_text
    finally:
        # Don't block on downloads that are no longer needed.
        pool.shutdown(wait=False, cancel_futures=True)

    return None


def stream_assistant_response():
    response_stream = ollama.chat(
        model=MODEL, messages=assistant_convo, stream=True, keep_alive=KEEP_ALIVE
    )
    parts = []
    print('ASSISTANT:')
    for chunk in response_stream:
        content = chunk['message']['content']
        print(content, end='', flush=True)
        parts.append(content)

    # Don't keep reasoning text in history: it would be re-processed on every later turn.
    assistant_convo.append({'role': 'assistant', 'content': strip_think(''.join(parts))})
    print('\n\n')


def main():
    while True:
        prompt = input('USER\n')
        assistant_convo.append({'role': 'user', 'content': prompt})
        if search_or_not():
            context = ai_search()

            if context:
                prompt = f'SEARCH RESULT: {context} \n\n USER PROMPT: {prompt}'
            else:
                prompt = (
                    f'USER PROMPT: \n{prompt} \n\nFAILED SEARCH: \nThe '
                    'AI search model was unable to extract any reliable data. Explain that '
                    'and ask if the user would like you to search again or respond '
                    'without web search context. Do not respond if a search was needed '
                    'and you are getting this message with anything but the above request '
                    'of how the user would like to proceed'
                )

            # Keep the original request in the history, augmented with search context.
            assistant_convo[-1] = {'role': 'user', 'content': prompt}

        stream_assistant_response()


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\n\nInterrupted.')
