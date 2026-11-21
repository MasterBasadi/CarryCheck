from pathlib import Path
from parser import extract_players


# Locate all locally stored Valorant screenshots for parser testing.
folder = Path("screenshots")

images = sorted(
    p for p in folder.iterdir()
    if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
)

# Run the reusable parser against each screenshot without Discord.
for image_path in images:

    print(f"\nMATCH: {image_path.name}")
    print("=" * 50)

    try:
        # Read the screenshot as bytes and extract its player statistics.
        image_bytes = image_path.read_bytes()
        players = extract_players(image_bytes)

    except ValueError as error:
        # Report validation failures without stopping the remaining tests.
        print(f"Parser failed: {error}")
        continue

    # Display each player's extracted statistics and team assignment.
    for i, player in enumerate(players, start=1):
        kda = (
            f"{player['kills']}/{player['deaths']}/{player['assists']}"
            if player["kills"] is not None
            else "NEEDS REVIEW"
        )

        # Mark the screenshot owner so we can verify highlight detection.
        marker = (
            " <-- HIGHLIGHTED PLAYER"
            if player.get("is_highlighted", False)
            else ""
        )

        # Print the player's statistics and highlight identification.
        print(
            f"{i}. {player['username']} | "
            f"{player['team']} | "
            f"Score: {player['performance_score']} | "
            f"KDA: {kda}{marker}"
        )

    # Confirm how many player records were extracted from this screenshot.
    print(f"Total players: {len(players)}")