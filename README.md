# LinkedIn Agent

A CrewAI project that researches a topic, analyzes a YouTube video, and drafts a ready-to-publish LinkedIn post in your writing style.

## What It Does

- Uses Serper for recent web research.
- Uses a YouTube search tool for video insights.
- Uses local knowledge samples from `knowledge/`.
- Uses writing rules from `skills/linkedin-writing/`.
- Writes the final draft to `linkedin_post.md`.

## Requirements

- Python 3.10 to 3.13
- `uv`
- OpenAI-compatible API key
- Serper API key

## Setup

```powershell
uv sync
Copy-Item .env.example .env
```

Then update `.env` with your real keys:

```env
OPENAI_API_KEY=...
SERPER_API_KEY=...
```

## Run

```powershell
uv run linkedin_agent
```

The app asks for:

- LinkedIn post topic
- YouTube video URL

After the crew finishes, the final post is printed in the terminal and written to `linkedin_post.md`.

## Project Structure

```text
knowledge/                         Example posts used for writing style
skills/linkedin-writing/SKILL.md    LinkedIn writing guidelines
src/linkedin_agent/main.py          Main runnable agent workflow
src/linkedin_agent/crew.py          Default CrewAI template class
```

## Security

Do not commit `.env`. Use `.env.example` for placeholders only.
