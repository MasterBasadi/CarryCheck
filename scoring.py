import json
from pathlib import Path



def score_match(players):

    # Define the relative weights for Performance Score and KDA.
    SCORE_WEIGHT = 0.90
    KDA_WEIGHT = 0.10

    # Define the thresholds used to assign performance verdicts.
    CARRY_THRESHOLD = 1.30
    THROW_THRESHOLD = 0.60

    # Separate the players into their respective teams.
    teams = {
        "RED": [],
        "BLUE": []
    }

    # Organize all players according to their detected team.
    for player in players:
        team = player.get("team")

        # Reject unknown teams before calculating ratings.
        if team not in teams:
            raise ValueError("Unknown player team detected.")

        teams[team].append(player)

    # Store the final ratings for all players in the match.
    results = []

    # Analyze the red and blue teams independently.
    for team_name, team_players in teams.items():

        # Require exactly five players for a standard Valorant match.
        if len(team_players) != 5:
            raise ValueError(
                f"{team_name} has {len(team_players)} players."
            )

        # Require verified Performance Scores for all five teammates.
        complete = all(
            type(player.get("performance_score")) is int
            and player.get("score_status") in {
                "OK",
                "AUTO_ZERO",
                "MANUAL_VERIFIED",
                "USER_PROVIDED"
            }
            for player in team_players
        )

        # Avoid calculating team ratings with missing Performance Scores.
        if not complete:
            for player in team_players:

                # Preserve incomplete players for Discord's review response.
                results.append({
                    "username": player["username"],
                    "is_highlighted": player.get(
                        "is_highlighted", False
                    ),
                    "team": team_name,
                    "score": player["performance_score"],
                    "team_average": None,
                    "verdict": "NEEDS REVIEW"
                })

            continue

        # Calculate the team's average Performance Score.
        scores = [
            player["performance_score"]
            for player in team_players
        ]

        average_score = sum(scores) / len(scores)

        # Collect reliable KDA values for calculating the team's KDA baseline.
        reliable_kdas = []

        for player in team_players:

            # Ignore KDA values when our OCR readings disagreed.
            if player.get("kda_status") != "AGREED":
                continue

            # Ensure all three KDA statistics contain integer values.
            if not all(
                type(player.get(key)) is int
                for key in ("kills", "deaths", "assists")
            ):
                continue

            # Calculate an adjusted KDA ratio without dividing by zero.
            kda = (
                player["kills"] + 0.5 * player["assists"]
            ) / (player["deaths"] + 1)

            reliable_kdas.append(kda)

        # Only establish a KDA baseline when three players have reliable data.
        average_kda = None

        if len(reliable_kdas) >= 3:
            average_kda = (
                sum(reliable_kdas) / len(reliable_kdas)
            )

        # Generate a rating for each player on the current team.
        for player in team_players:

            # Read the player's verified Performance Score.
            score = player["performance_score"]

            # Compare the player's score against their team's average.
            score_ratio = (
                score / average_score
                if average_score > 0 else 1.0
            )

            # Use Performance Score alone until reliable KDA data is available.
            combined_ratio = score_ratio

            # Add the KDA component when the player's statistics are reliable.
            if (
                average_kda is not None
                and average_kda > 0
                and player.get("kda_status") == "AGREED"
            ):

                # Calculate the player's adjusted KDA ratio.
                player_kda = (
                    player["kills"] + 0.5 * player["assists"]
                ) / (player["deaths"] + 1)

                # Compare the player's KDA against the team baseline.
                relative_kda = player_kda / average_kda

                # Limit unusually high or low KDA ratios.
                relative_kda = max(
                    0.5,
                    min(relative_kda, 1.5)
                )

                # Combine the two metrics using our chosen weights.
                combined_ratio = (
                    SCORE_WEIGHT * score_ratio
                    + KDA_WEIGHT * relative_kda
                )

            # Award carrying status to any player exceeding our threshold.
            if combined_ratio >= CARRY_THRESHOLD:
                verdict = "CARRYING"

            # Assign throwing status to players below the lower threshold.
            elif combined_ratio <= THROW_THRESHOLD:
                verdict = "THROWING"

            # Give all remaining players the neutral rating.
            else:
                verdict = "HOLDING YOUR OWN"

            # Preserve the highlighted player for Discord's personalized roast.
            results.append({
                "username": player["username"],
                "is_highlighted": player.get(
                    "is_highlighted", False
                ),
                "team": team_name,
                "score": score,
                "team_average": round(average_score, 1),
                "verdict": verdict,
                "rating_ratio": round(combined_ratio, 2)
            })

    # Return the calculated ratings to our Discord bot.
    return results

def main():
    # Find the JSON files generated by our screenshot processing script.
    files = sorted(Path("debug").glob("*_players.json"))

    # Report missing files instead of running with no match data.
    if not files:
        print("No player JSON files found.")
        return

    for file_path in files:
        # Load the extracted player statistics from the current JSON file.
        with open(file_path, "r", encoding="utf-8") as file:
            players = json.load(file)

        # Run the CarryCheck algorithm on the current match.
        results = score_match(players)

        print(f"\nMATCH: {file_path.stem}")
        print("=" * 45)

        # Display the ratings separately for each team.
        for team in ["RED", "BLUE"]:
            print(f"\n{team} TEAM")

            for player in results:
                if player["team"] == team:
                    print(
                        f"{player['username']}: "
                        f"{player['verdict']} "
                        f"(Score: {player['score']})"
                    )


# Run the local test only when this file is executed directly.
if __name__ == "__main__":
    main()