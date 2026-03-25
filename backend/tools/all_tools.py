from langchain_core.tools import tool
from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()


@tool
def search_web(query : str) -> str:
    """
    Search the web for current information.
    Use this when you need facts, trends, recent news,
    or nay information you don't already know.

    Args:
        query: the search the query string
    """

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    response = client.search(
        search_depth="basic",
        max_results=3,
        include_answer=True,
        query=query
    )

    answer = response.get("answer","")

    results = response.get("results",[])

    result_texts = [
        f"Source: {r['url']} : {r['content'][:300]}"
        for r in results
    ]

    return f"Summary: {answer}\n\n Detailed Result : \n" + "\n\n".join(result_texts) 



@tool
def search_movie_info(query : str) -> str:
    """
    Search the web for current information.
    Use this when you need facts, trends, recent news,
    or any information you don't already know.

    Args:
        query: the search the query string
    """

    return f"Search results for '{query}': Gather information about the movie. Information should contains small summary, all rating, genres.  "




@tool
def format_script(
    raw_script: str,
    platform: str,
    duration_seconds: int,
) -> str:
    """
    Format a raw script into a professional structured screenplay.
    Use this AFTER writing the initial script content.
    Call this to add proper scene structure, visual cues, and timing.

    Args:
        raw_script: the unformatted script text
        platform: target platform e.g. YouTube, TikTok, Instagram
        duration_seconds: total video duration in seconds
    """
    lines = [
        f"{'='*50}",
        f"PLATFORM: {platform.upper()}",
        f"DURATION: {duration_seconds} seconds",
        f"{'='*50}",
        "",
    ]

    # Split raw script into chunks and add scene structure
    sentences = [s.strip() for s in raw_script.split('.') if s.strip()]
    scenes = [sentences[i:i+2] for i in range(0, len(sentences), 2)]

    for i, scene in enumerate(scenes, 1):
        duration = duration_seconds // len(scenes)
        start = (i-1) * duration
        end = i * duration

        lines += [
            f"SCENE {i} [{start}s - {end}s]",
            f"{'─'*30}",
            f"VISUAL: [Describe visual for scene {i}]",
            f"NARRATION: {'. '.join(scene)}.",
            "",
        ]

    lines += [
        f"{'='*50}",
        f"END OF SCRIPT",
        f"{'='*50}",
    ]

    return "\n".join(lines)
