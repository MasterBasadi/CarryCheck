import os
import discord
from discord.ext import commands
from dotenv import load_dotenv
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from discord import app_commands
import asyncio
from parser import inspect_scoreboard, extract_players
from scoring import score_match
from collections import defaultdict, deque
from time import monotonic
from math import ceil
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

# Load the bot's private credentials from the local .env file.
load_dotenv()

token = os.getenv("DISCORD_TOKEN")
guild_id = os.getenv("DISCORD_GUILD_ID")

# Stop startup if either required Discord configuration value is missing.
if not token or not guild_id:
    raise RuntimeError("Missing Discord token or server ID in .env")

# Identify the Discord server where we will test our bot.
test_guild = discord.Object(id=int(guild_id))


# Define the bot and configure its Discord connection.
class CarryCheckBot(commands.Bot):

    def __init__(self):
        # Use default intents because slash commands do not need message-reading access.
        intents = discord.Intents.default()
        super().__init__(command_prefix="!", intents=intents)

    async def setup_hook(self):
        # Register our slash commands specifically in the testing server.
        self.tree.copy_global_to(guild=test_guild)
        synced = await self.tree.sync(guild=test_guild)

        # Display the number of commands registered with Discord.
        print(f"Synced {len(synced)} commands")

# Create the bot instance before registering commands.
bot = CarryCheckBot()


# Keep a history of recent requests for each Discord user.
request_history = defaultdict(deque)

# Limit OCR processing to one background worker.
ocr_executor = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="carrycheck-ocr"
)

# Keep the OCR worker marked busy until its current job finishes.
ocr_busy = Lock()


def check_ten_minute_limit(user_id):
    # Read the current time using a clock unaffected by system time changes.
    now = monotonic()

    # Retrieve the request history belonging to this Discord user.
    history = request_history[user_id]

    # Remove requests older than our 10-minute monitoring window.
    while history and now - history[0] >= 600:
        history.popleft()

    # Reject another request when five recent requests already exist.
    if len(history) >= 5:
        remaining = 600 - (now - history[0])
        return max(1, ceil(remaining))

    # Record the accepted request before allowing further processing.
    history.append(now)

    # Return zero when the request is within the limit.
    return 0

# Connect screenshot validation, OCR extraction, and performance scoring.
def analyze_scoreboard(image_bytes, last_score=None):

    # Check whether the uploaded image contains a Valorant scoreboard.
    inspection = inspect_scoreboard(image_bytes)

    # Reject images missing the required scoreboard headings.
    if not inspection["valid"]:
        return None

    # Extract all 10 players and their statistics from the screenshot.
    players = extract_players(image_bytes)

    # Apply a user-provided correction when OCR missed the final score.
    if last_score is not None:

        # Reject values outside the supported Performance Score range.
        if not 0 <= last_score <= 999:
            raise ValueError("Score must be between 0 and 999.")

        # Only allow corrections when the final player's score is missing.
        if (
            len(players) != 10
            or players[-1]["performance_score"] is not None
        ):
            raise ValueError(
                "The final player's score is not missing."
            )

        # Check the previous score because the scoreboard is sorted.
        previous = players[-2]["performance_score"]

        # Reject corrections that break descending score order.
        if previous is None or last_score > previous:
            raise ValueError(
                "Corrected score exceeds the previous player's score."
            )

        # Store the correction without changing the original screenshot.
        players[-1]["performance_score"] = last_score
        players[-1]["score_status"] = "USER_PROVIDED"

    # Calculate player ratings using the corrected team statistics.
    ratings = score_match(players)

    # Return the match ratings to the Discord command.
    return ratings

# Create a slash command to check whether CarryCheck is responding.
@bot.tree.command(
    name="ping",
    description="Check whether CarryCheck is online"
)
async def ping(interaction: discord.Interaction):
    # Reply privately to the user who tested the command.
    await interaction.response.send_message(
        "CarryCheck is online!",
        ephemeral=True
    )

# Register a slash command for uploading Valorant screenshots.
@bot.tree.command(
    name="judge",
    description="Analyze a Valorant scoreboard screenshot"
)

# Describe the screenshot and optional manual score correction.
@app_commands.describe(
    screenshot="Upload your Valorant scoreboard",
    last_score="Correct the final player's score if OCR misses it"
)
@app_commands.checks.cooldown(1, 30.0)
async def judge(
    interaction: discord.Interaction,
    screenshot: discord.Attachment,
    last_score: int | None = None
):

    # Check how many screenshots this user submitted during the last 10 minutes.
    remaining = check_ten_minute_limit(interaction.user.id)

    # Privately reject requests exceeding five submissions in 10 minutes.
    if remaining > 0:
        await interaction.response.send_message(
            f"Slow down! You've reached 5 requests in 10 minutes. "
            f"Try again in {remaining} seconds.",
            ephemeral=True
        )
        return

    # Reject files larger than 5 MB to limit resource consumption.
    if screenshot.size > 5 * 1024 * 1024:
        await interaction.response.send_message(
            "Your image exceeds the 5 MB limit.",
            ephemeral=True
        )
        return

    # Accept only PNG and JPEG image attachments.
    if screenshot.content_type not in ("image/png", "image/jpeg"):
        await interaction.response.send_message(
            "Please upload a PNG or JPEG scoreboard.",
            ephemeral=True
        )
        return

    # Acknowledge the command before downloading and checking the image.
    await interaction.response.defer(
        ephemeral=True,
        thinking=True
    )

    try:
        # Download the attachment into memory instead of storing it.
        image_bytes = await screenshot.read()

        # Verify the downloaded data does not exceed our five-megabyte limit.
        if len(image_bytes) > 5 * 1024 * 1024:
            await interaction.followup.send(
                "The downloaded image exceeds the 5 MB limit.",
                ephemeral=True
            )
            return

        # Inspect the image format and dimensions using Pillow.
        with Image.open(BytesIO(image_bytes)) as image:
            width, height = image.size

            # Reject files whose actual format differs from an allowed format.
            if image.format not in ("PNG", "JPEG"):
                await interaction.followup.send(
                    "Unsupported image format.",
                    ephemeral=True
                )
                return

            # Reject extremely small or large images before processing.
            if (
                width < 600
                or height < 350
                or width * height > 8_000_000
            ):
                await interaction.followup.send(
                    "Unsupported image dimensions.",
                    ephemeral=True
                )
                return

            # Verify the image file structure before further processing.
            image.verify()

    except (UnidentifiedImageError, OSError, ValueError):
        # Handle corrupted or incorrectly formatted image files.
        await interaction.followup.send(
            "I couldn't read that image.",
            ephemeral=True
        )
        return

    except discord.HTTPException:
        # Handle errors downloading an attachment from Discord.
        await interaction.followup.send(
            "Image download failed. Please retry.",
            ephemeral=True
        )
        return

    # Reject the request when another screenshot is being processed.
    if not ocr_busy.acquire(blocking=False):
        await interaction.followup.send(
            "CarryCheck is busy analyzing another screenshot. "
            "Please try again shortly.",
            ephemeral=True
        )
        return

    try:
        # Retrieve the event loop responsible for our Discord bot.
        loop = asyncio.get_running_loop()

        # Submit the OCR and scoring work to our single background worker.
        future = loop.run_in_executor(
            ocr_executor,
            analyze_scoreboard,
            image_bytes,
            last_score
        )

        # Release the worker only after its actual processing finishes.
        future.add_done_callback(
            lambda finished: ocr_busy.release()
        )

    except Exception as error:
        # Release the worker if the OCR job could not be submitted.
        ocr_busy.release()

        # Log the scheduling failure without exposing internal details.
        print(f"OCR scheduling error: {error}")

        # Privately explain that the screenshot was not processed.
        await interaction.followup.send(
            "CarryCheck couldn't start image processing.",
            ephemeral=True
        )
        return

    try:
        # Give OCR up to 90 seconds to produce its analysis result.
        ratings = await asyncio.wait_for(
            asyncio.shield(future),
            timeout=90
        )

    except asyncio.TimeoutError:
        # Report the timeout while the background worker finishes safely.
        await interaction.followup.send(
            "This screenshot took too long to process. "
            "Please try again shortly.",
            ephemeral=True
        )
        return

    except ValueError as error:
        # Explain expected validation or correction failures privately.
        await interaction.followup.send(
            f"Scoreboard review failed: {error}",
            ephemeral=True
        )
        return

    except Exception as error:
        # Keep unexpected processing details in the local terminal logs.
        print(f"CarryCheck analysis error: {error}")

        # Ask the user to retry without exposing technical information.
        await interaction.followup.send(
            "I couldn't analyze that scoreboard. "
            "Please try another screenshot.",
            ephemeral=True
        )
        return

    # Reject images that do not contain the expected Valorant scoreboard.
    if ratings is None:
        await interaction.followup.send(
            "I couldn't recognize a Valorant scoreboard. "
            "Upload the post-match Performance Score screen.",
            ephemeral=True
        )
        return

    # Create a Discord embed to display the match analysis.
    embed = discord.Embed(
        title="CarryCheck Match Results",
        description="Here's how everyone performed.",
        color=discord.Color.blurple()
    )

    # Define labels for the possible performance verdicts.
    verdict_labels = {
        "CARRYING": "CARRYING 🔥 🤩",
        "THROWING": "THROWING 😭",
        "HOLDING YOUR OWN": "HOLDING YOUR OWN 😁",
        "NEEDS REVIEW": "NEEDS REVIEW ❔"
    }

    # Display players separately for the red and blue teams.
    for team in ["RED", "BLUE"]:

        # Store each player's formatted result within their team.
        team_lines = []

        for player in ratings:

            # Skip players belonging to the other team.
            if player["team"] != team:
                continue

            # Read the player's calculated verdict and Performance Score.
            verdict = player["verdict"]
            score = player["score"]

            # Display missing Performance Scores as unknown.
            score_text = str(score) if score is not None else "?"

            # Prevent special Discord formatting inside extracted usernames.
            username = discord.utils.escape_markdown(
                discord.utils.escape_mentions(player["username"])
            )

            # Format the player's name, verdict, and Performance Score.
            label = verdict_labels.get(verdict, verdict)

            team_lines.append(
                f"{username}: {label} (Score: {score_text})"
            )

        # Add the current team's results to the Discord embed.
        embed.add_field(
            name=f"{team} TEAM",
            value="\n".join(team_lines) or "No players found.",
            inline=False
        )

    # Find the player marked as highlighted by the screenshot parser.
    highlighted = next(
        (
            player for player in ratings
            if player.get("is_highlighted", False)
        ),
        None
    )

    # Generate one personalized comment when the highlighted player is found.
    if highlighted is not None:

        # Escape the username to prevent unwanted Discord formatting.
        username = discord.utils.escape_markdown(
            discord.utils.escape_mentions(
                highlighted["username"]
            )
        )

        # Retrieve the player's verdict and performance statistics.
        verdict = highlighted["verdict"]
        score = highlighted["score"]
        team_average = highlighted["team_average"]

        # Praise players whose performance qualifies as carrying.
        if verdict == "CARRYING":
            message = (
                f"{username} was putting the whole team on their back. Absolute cinema. 🔥 "
            )

        # Roast players whose performance qualifies as throwing.
        elif verdict == "THROWING":
            message = (
                f"{username} was a walking ult orb. Might be time for the practice range. 💀"
            )

        # Avoid judging a player whose statistics remain uncertain.
        elif verdict == "NEEDS REVIEW":
            message = (
                f"{username} escaped judgment because some scores still need checking. 🤨"
            )

        # Praise average performers who exceeded their team's average.
        elif score >= team_average:
            message = (
                f"{username} pulled their weight. Respectable performance. 👏"
            )

        # Lightly roast average performers who scored below their team.
        else:
            message = (
                f"{username} got carried a little. But, at least they carried the team morale. 😭"
            )

        # Add the personalized comment after both teams' results.
        embed.add_field(
            name="🎯 YOUR CARRYCHECK VERDICT",
            value=message,
            inline=False
        )

    else:
        # Explain when the highlighted row could not be identified.
        embed.add_field(
            name="🎯 YOUR CARRYCHECK VERDICT",
            value="Couldn't identify the highlighted player.",
            inline=False
        )

    # Explain missing verdicts when OCR returned uncertain score data.
    if any(
        player["verdict"] == "NEEDS REVIEW"
        for player in ratings
    ):
        embed.set_footer(
            text="Some scores need verification before rating."
        )

    # Indicate when a verdict includes a user-provided score correction.
    if last_score is not None:

        # Keep the user informed about any remaining incomplete team data.
        still_uncertain = any(
            player["verdict"] == "NEEDS REVIEW"
            for player in ratings
        )

        # Explain whether all scores were available after correction.
        footer = "Final player's score was entered manually."

        if still_uncertain:
            footer += " Other scores still need review."

        embed.set_footer(text=footer)

    # Check that the command was used in a channel where results can be posted.
    if interaction.channel is None:
        await interaction.edit_original_response(
            content="I couldn't find a channel for these results."
        )
        return

    try:
        # Publish the completed verdict publicly for everyone in the channel.
        await interaction.channel.send(
            embed=embed,
            allowed_mentions=discord.AllowedMentions.none()
        )

    except (discord.Forbidden, discord.HTTPException) as error:
        # Log failures caused by missing permissions or Discord API errors.
        print(f"Could not publish CarryCheck results: {error}")

        # Privately explain why the completed results were not posted.
        await interaction.edit_original_response(
            content=(
                "I analyzed the screenshot, but couldn't post the results. "
                "Check my Send Messages and Embed Links permissions."
            )
        )
        return

    # Replace the private processing indicator with a confirmation message.
    await interaction.edit_original_response(
        content="CarryCheck results posted in this channel!"
    )

# Respond privately when a user triggers the command cooldown.
@judge.error
async def judge_error(
    interaction: discord.Interaction,
    error: app_commands.AppCommandError
):
    # Give the user a retry time when they submit too frequently.
    if isinstance(error, app_commands.CommandOnCooldown):
        message = (
            f"Slow down! Try again in "
            f"{error.retry_after:.0f} seconds."
        )

        # Send the error through whichever interaction response is available.
        if interaction.response.is_done():
            await interaction.followup.send(
                message, ephemeral=True
            )
        else:
            await interaction.response.send_message(
                message, ephemeral=True
            )

        # Log unexpected slash command failures for developer troubleshooting.
        print(f"Unexpected /judge error: {error!r}")

        # Choose a private response method based on interaction state.
        if interaction.response.is_done():
            await interaction.followup.send(
                "CarryCheck encountered an unexpected error.",
                ephemeral=True
            )

        else:
            # Respond privately when Discord has not received an acknowledgement.
            await interaction.response.send_message(
                "CarryCheck encountered an unexpected error.",
                ephemeral=True
            )

# Start the bot using our private Discord token.
bot.run(token)