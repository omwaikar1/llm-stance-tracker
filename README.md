# How do people talk about OpenAI and Anthropic?

A semester-long project by a team of three at Binghamton University. We collected posts from
Bluesky, 4chan's /g/ board and YouTube, labeled each post's stance toward the two AI labs with a
language model, tested the differences statistically, and built a dashboard to explore them.

OpenAI and Anthropic come up constantly online, and we wanted to know whether different
communities actually judge them differently. The hardest part was knowing how far to trust our own
labels: checking them by hand showed the model leaned toward Anthropic, which changed how
confidently we could state our results.

![Dashboard: net stance over time](project_03/report/figures/tool_net_stance.png)

## How it works

1. **Collect:** one collector per platform, run on a schedule on a Linux server.
2. **Clean and select:** shared format, duplicates removed, English posts only.
3. **Label:** Llama 3.3 70B (through OpenRouter) marks each post positive, neutral, negative or
   not about the lab, separately for each lab.
4. **Check:** the labels are compared with labels we wrote by hand.
5. **Analyze and show:** statistical tests and a Streamlit dashboard.

## What we found

Data: 392,977 labeled posts, 28 September to 28 November 2026. "Net stance" is the share of
positive posts minus the share of negative posts.

- **Platforms differ, but only slightly** (Cramér's V, a 0-to-1 measure of how large a difference
  is, was about 0.07 to 0.08). Bluesky was the least negative toward both labs.
- **News moved platforms differently.** After Anthropic's IPO, net stance toward Anthropic on
  YouTube fell by 43 points, while Bluesky and 4chan barely changed.
- **Anthropic scored higher than OpenAI on every platform, but we do not trust that gap fully.**
  Checking the model against hand labels shrank it on each platform, and every corrected 95%
  interval included zero.

The last point is the main lesson: the classifier agreed reasonably with people overall, but much
less on posts that were actually about a lab.

Posts are also untrusted input to the model: several are labeled in one request, so a post written
as an instruction could sway the labels. We did not test or guard against this.

## Repository

| Folder | What is in it |
|---|---|
| [`project_01/code`](project_01/code) | Data collectors for Bluesky, 4chan and YouTube |
| [`project_02/code`](project_02/code) | Cleaning, labeling pipeline, validation and exploratory analysis |
| [`project_03/code`](project_03/code) | Research-question tests and the dashboard |
| `project_0*/proposal`, `project_0*/report` | The written proposals and reports for each stage |

## Running it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
cd project_03/code
uv sync
uv run pytest -q
```

The collected posts are not part of this repository, so the dashboard needs a data snapshot you
build yourself with the collectors and the pipeline:

```bash
P3_SNAPSHOT_DIR=/path/to/snapshot uv run streamlit run app.py
```

## Team

| Member | Main work |
|---|---|
| **Om Waikar** | Bluesky collector; cleaning, selection and labeling pipeline; frozen data snapshot; dashboard; platform comparison (RQ1); negative control |
| **Atharva Tupe** | 4chan collector and shared helpers; exploratory figures; news-event analysis (RQ2) |
| **Samruddhi Navale** | YouTube collector and cleaning; dataset summaries and figures; cross-platform gap analysis (RQ3) |

We all hand-labeled posts. We also used AI coding assistants (Claude Code, ChatGPT and Codex).
