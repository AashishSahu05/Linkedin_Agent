import os
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.knowledge.knowledge_config import KnowledgeConfig
from crewai.knowledge.source.text_file_knowledge_source import TextFileKnowledgeSource
from crewai_tools import SerperDevTool, YoutubeVideoSearchTool
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
skills_dir = PROJECT_ROOT / "skills"
knowledge_dir = PROJECT_ROOT / "knowledge"
knowledge_files = [
    path
    for path in sorted(knowledge_dir.glob("*.txt"))
    if path.is_file() and path.stat().st_size > 0
]

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")


youtube_video_search_tool = YoutubeVideoSearchTool()
web_researcher_tool = SerperDevTool()
linkedin_knowledge_sources = (
    [TextFileKnowledgeSource(file_paths=knowledge_files)]
    if knowledge_files
    else None
)


web_researcher = Agent(
    role="Web Researcher",
    goal="Find the latest and most insightful information about {topic} from the web",
    backstory="""You are a senior research analyst who excels at finding high-quality, recent
    information from the internet. You focus on finding unique insights, statistics,
    expert opinions, and real-world examples that would make great talking points for
    a LinkedIn post. You ignore fluff and focus on substance.""",
    tools=[web_researcher_tool],
    verbose=True,
)

youtube_video_researcher = Agent(
    role="Youtube Researcher",
    goal="Extract the most valuable insights from a YouTube video about {topic}",
    backstory="""You are an expert at analyzing video content and extracting the key takeaways
    that audiences find most valuable. You focus on unique perspectives, memorable
    quotes, frameworks, and actionable advice shared in the video. You always note
    the speaker's main argument and supporting points.""",
    tools=[youtube_video_search_tool],
    verbose=True,
)

linkedin_post_writer = Agent(
    role="Linkedin Post Writer",
    goal="Write a viral LinkedIn post about {topic} that gets high engagement",
    backstory="""You are a top LinkedIn ghostwriter who has written posts for tech leaders with
    millions of impressions. You know that great LinkedIn posts start with a killer
    hook in the first line, use short punchy paragraphs, tell a story or share a
    strong opinion, and end with a clear takeaway or question. You never write generic
    corporate fluff. Every post has personality and edge. You have access to a
    knowledge base of past LinkedIn posts: query it for tone, pacing, hook patterns,
    and phrasing, then write something new about {topic}, not a copy.""",
    skills=[str(skills_dir)],
    knowledge_sources=linkedin_knowledge_sources,
    knowledge_config=KnowledgeConfig(results_limit=5, score_threshold=0.35),
    verbose=True,
)


web_researcher_task = Task(
    max_retries=0,
    description="""Research the topic '{topic}' on the web.

    Find:
    - 3-5 key insights or trends about this topic
    - Any interesting statistics or data points
    - Expert opinions or hot takes
    - Real-world examples or case studies

    Focus on recent, high-quality sources. This research will be used to write a LinkedIn post.""",
    expected_output="""A research brief with 3-5 key insights about {topic}, including relevant stats,
    expert opinions, and examples. Each insight should be a short paragraph.""",
    agent=web_researcher,
    verbose=True,
)

youtube_search_task = Task(
    max_retries=0,
    description="""Analyze the YouTube video at {youtube_video_url} about the topic '{topic}'.

    Extract:
    - The speaker's main argument or thesis
    - 3 most valuable takeaways from the video
    - Any memorable quotes or frameworks mentioned
    - Practical advice or actionable tips shared

    This research will be used to write a LinkedIn post.""",
    expected_output="""A summary of the video's key insights including the main argument, top 3 takeaways,
    notable quotes, and actionable advice.""",
    agent=youtube_video_researcher,
    verbose=True,
)

linkedin_post_writing_task = Task(
    max_retries=0,
    description="""Using the web research and YouTube video insights provided to you, write a LinkedIn post about '{topic}'.

    Use your knowledge base of past LinkedIn posts in the knowledge folder. Retrieve
    relevant excerpts to match voice, structure, and hook style. Facts and claims must
    still come from the web and YouTube research below, not from old posts.

    Post requirements:
    - Start with a strong hook
    - Keep it between 150-200 words
    - Use short paragraphs
    - Include insights from both the web research and the video
    - End with a question or call-to-action to drive comments
    - Add 3-5 relevant hashtags at the end
    - Tone: professional but conversational, opinionated, not generic

    Do not use emojis excessively. Max 2-3 emojis in the entire post.""",
    expected_output="""A ready-to-publish LinkedIn post between 150-300 words, with a strong hook,
    insights from research, and a closing CTA. Include hashtags at the end.""",
    agent=linkedin_post_writer,
    context=[web_researcher_task, youtube_search_task],
    output_file="linkedin_post.md",
    human_input=True,
    verbose=True,
)


crew = Crew(
    agents=[web_researcher, youtube_video_researcher, linkedin_post_writer],
    tasks=[web_researcher_task, youtube_search_task, linkedin_post_writing_task],
    process=Process.sequential,
)


def generate_linkedin_post(topic: str, youtube_video_url: str) -> str:
    """Run the LinkedIn agent and return the final post text."""
    topic = topic.strip()
    youtube_video_url = youtube_video_url.strip()

    if not topic:
        raise ValueError("Topic cannot be empty.")
    if not youtube_video_url:
        raise ValueError("YouTube URL cannot be empty.")

    result = crew.kickoff(
        inputs={
            "topic": topic,
            "youtube_video_url": youtube_video_url,
        }
    )
    return result.raw


def main() -> None:
    """Prompt for topic and YouTube URL, run the crew, and print the final post."""
    topic = input("Topic for the LinkedIn post: ").strip()
    while not topic:
        topic = input("Topic cannot be empty. Try again: ").strip()

    youtube_video_url = input("YouTube video URL: ").strip()
    while not youtube_video_url:
        youtube_video_url = input("YouTube URL cannot be empty. Try again: ").strip()

    print(generate_linkedin_post(topic, youtube_video_url))


def run() -> None:
    main()


if __name__ == "__main__":
    main()
