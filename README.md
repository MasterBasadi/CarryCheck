# CarryCheck 🎯

**CarryCheck** is a Discord bot that analyzes VALORANT post-match scoreboards and tells players whether they carried, held their own, or threw the match. Upload a screenshot with `/judge` to get a breakdown of both teams and a personalized verdict.

Built with Python, OCR, computer vision, and a team-relative scoring algorithm. Packaged with Docker and deployed on AWS EC2.

## Demo

**Example 1: Team results and a personalized roast**

![CarryCheck classifies both teams and generates a verdict](assets/judge-result1.png)

**Example 2: Multiple players carrying on the same team**

![CarryCheck identifies multiple carrying players on each team](assets/judge-result2.png)

## Features

- **Screenshot analysis:** Reads player names, performance scores, and KDA from supported VALORANT post-match scoreboards.
- **Team detection:** Separates players into red and blue teams and identifies the highlighted player.
- **Performance ratings:** Assigns **CARRYING**, **HOLDING YOUR OWN**, or **THROWING** based on performance relative to teammates.
- **Personalized verdicts:** Generates a playful roast or compliment for the highlighted player.
- **Discord integration:** Provides `/judge` for screenshot analysis and `/ping` for a quick connectivity check.
- **Safer OCR handling:** Flags uncertain KDA readings instead of silently treating them as reliable values.

## How it works

1. **Image validation:** Checks the uploaded file before processing.
2. **OCR and image processing:** EasyOCR and OpenCV identify the scoreboard layout, player rows, names, scores, and KDA values.
3. **Team and player identification:** Color-based analysis separates teams and detects the highlighted row.
4. **Scoring:** A team-relative algorithm primarily weights performance score, with a smaller KDA component when enough reliable KDA data is available.
5. **Discord response:** The bot posts both teams' classifications and a verdict for the highlighted player.

The scoring system allows multiple players on the same team to receive the same classification. It compares each player with their teammates rather than relying on a fixed match-wide score cutoff.

## Tech stack

| Area | Technology |
| --- | --- |
| Language | Python |
| Discord bot | discord.py |
| OCR | EasyOCR |
| Image processing | OpenCV, NumPy |
| Row detection | SciPy |
| Containerization | Docker, Docker Compose |
| Cloud deployment | AWS EC2 |

## Run the bot

### Requirements

- Docker and Docker Compose
- A Discord application with a bot token
- A Discord server where you have permission to install the bot

**1. Configure the bot**

Create a `.env` file in the project root:

```dotenv
DISCORD_TOKEN=your_discord_bot_token
DISCORD_GUILD_ID=your_discord_server_id
```

Install the application in your Discord server with the required bot and application-command permissions. Keep `.env` out of version control.

**2. Start the container**

```bash
docker compose up -d --build
```

The first startup downloads the OCR models, so it takes longer than later starts.

**3. Check logs**

```bash
docker compose logs -f
```

**4. Try the bot in Discord**

Use `/ping` to check connectivity, then run `/judge` and attach a supported VALORANT scoreboard screenshot.

**5. Stop the bot**

```bash
docker compose down
```

## Deployment

CarryCheck was containerized with Docker and deployed to an AWS EC2 virtual machine. The deployment runs the same Discord bot and OCR pipeline used during local development. Cloud infrastructure does not need to remain online to review or reproduce the project.

## Current scope

CarryCheck supports VALORANT post-match scoreboards using the **Individually Sorted** view with **Performance Score** and **KDA** columns. OCR results can vary with screenshot quality, resolution, and UI changes. The current release focuses on single-match analysis rather than persistent player histories or leaderboards.

---

*CarryCheck is an independent project and is not affiliated with Riot Games.*
