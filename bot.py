import os
import discord
from discord.ext import commands
from dotenv import load_dotenv
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from discord import app_commands
import asyncio
from parser import inspect_scoreboard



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

# Allow only one OCR request to run at a time to protect system resources.
ocr_lock = asyncio.Lock()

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
@app_commands.describe(
    screenshot="Upload your Valorant scoreboard"
)
@app_commands.checks.cooldown(1, 30.0)
async def judge(
    interaction: discord.Interaction,
    screenshot: discord.Attachment
):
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


    # Reject additional requests while another screenshot is being processed.
    if ocr_lock.locked():
        await interaction.followup.send(
            "CarryCheck is busy analyzing another screenshot.",
            ephemeral=True
        )
        return

    try:
        # Limit OCR processing to one screenshot at a time.
        async with ocr_lock:

            # Run our image recognition function in a separate thread.
            result = await asyncio.to_thread(
                inspect_scoreboard,
                image_bytes
            )

    except Exception as error:
        # Log unexpected OCR errors without exposing internal details to users.
        print(f"Scoreboard recognition failed: {error}")

        # Tell the user that screenshot processing failed.
        await interaction.followup.send(
            "Something went wrong while reading your screenshot.",
            ephemeral=True
        )
        return

    # Reject screenshots missing the expected Valorant scoreboard headings.
    if not result["valid"]:
        await interaction.followup.send(
            "I couldn't recognize a Valorant scoreboard. "
            "Please upload the post-match Performance Score screen.",
            ephemeral=True
        )
        return

    # Confirm successful scoreboard recognition before extracting player data.
    await interaction.followup.send(
        "Valorant scoreboard detected!\n"
        f"Resolution: {width} x {height}\n"
        "Ready for player analysis.",
        ephemeral=True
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
        return

    # Preserve unexpected errors for debugging rather than hiding them.
    raise error

# Print the bot's username when the Discord connection is ready.
@bot.event
async def on_ready():
    print(f"Logged in as {bot.user}")


# Start the bot using our private Discord token.
bot.run(token)