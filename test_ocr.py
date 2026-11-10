import cv2
import easyocr
import numpy as np
import json
import re
from pathlib import Path
from scipy.signal import find_peaks

# Set up folders
folder = Path("screenshots")
debug = Path("debug")
debug.mkdir(exist_ok=True)

images = sorted(
    p for p in folder.iterdir()
    if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
)

if not images:
    raise FileNotFoundError("No screenshots found")

reader = easyocr.Reader(['en'], gpu=False)

for image_path in images:
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read {image_path.name}")
        continue

    height, width = image.shape[:2]

    print(f"\nProcessing: {image_path.name}")
    print("----------------------------")

    # Step 1: Find the KDA column heading
    detected = reader.readtext(image)

    kda_header = None

    for box, text, confidence in detected:
        clean = re.sub(r"[^A-Z]", "", text.upper())

        if clean == "KDA":
            kda_header = box
            break

    if kda_header is None:
        print("KDA heading not found")
        continue


    # Find Performance Score heading
    score_header = None

    for box, text, confidence in detected:
        clean = re.sub(r"[^A-Z]", "", text.upper())

        if "PERFORMANCE" in clean:
            score_header = box
            break

    if score_header is None:
        print("Performance Score heading not found")
        continue

    # Find horizontal center of score column
    score_box = np.array(score_header)
    score_center = int(score_box[:, 0].mean())

    # Define score column boundaries
    score_half_width = max(30, int(width * 0.035))

    score_x1 = max(0, score_center - score_half_width)
    score_x2 = min(width, score_center + score_half_width)

    # Determine KDA column coordinates
    header = np.array(kda_header)

    center_x = int(header[:, 0].mean())
    header_bottom = int(header[:, 1].max())
    header_width = int(np.ptp(header[:, 0]))
    header_height = int(np.ptp(header[:, 1]))

    half_width = max(35, int(header_width * 2.3))

    x1 = max(0, center_x - half_width)
    x2 = min(width, center_x + half_width)

    # Step 3: Detect horizontal row boundaries
    colors = np.median(
        image[:, x1:x2].astype(np.float32),
        axis=1
    )

    changes = np.linalg.norm(
        np.diff(colors, axis=0),
        axis=1
    )

    peaks, _ = find_peaks(
        changes,
        distance=max(12, int(header_height * 2.2)),
        prominence=7
    )

    # Look below the KDA heading
    lower = header_bottom + 4
    upper = min(height - 2, header_bottom + int(height * 0.55))

    candidates = [
        y for y in peaks
        if lower <= y <= upper
    ]

    if len(candidates) < 11:
        # Sort detected horizontal boundaries
        candidates = sorted(candidates)

        # Calculate distances between detected lines
        gaps = np.diff(candidates)

        # Keep distances that resemble player row spacing
        reasonable_gaps = [
            int(gap) for gap in gaps
            if height * 0.025 <= gap <= height * 0.075
        ]

        if len(reasonable_gaps) < 4:
            print("Could not estimate row spacing")
            continue

        # Estimate the typical distance between player rows
        row_spacing = int(round(np.median(reasonable_gaps)))

        # Find the first row boundary near the KDA heading
        expected_first = header_bottom + max(
            5, int(header_height * 0.8)
        )

        nearby = [
            int(y) for y in candidates
            if header_bottom < y < header_bottom + 2 * row_spacing
        ]

        if not nearby:
            print("First player row not found")
            continue

        first_boundary = min(
            nearby,
            key=lambda y: abs(y - expected_first)
        )

        # Correct for a missed first boundary
        while first_boundary - row_spacing > header_bottom + 3:
            first_boundary -= row_spacing

        # Reconstruct the 11 boundaries for 10 players
        boundaries = [
            first_boundary + i * row_spacing
            for i in range(11)
        ]

        if boundaries[-1] >= height:
            print("Player rows extend beyond the image")
            continue

        print(f"Estimated row spacing: {row_spacing}px")
        print(f"Detected boundaries: {boundaries}")

    # Keep the 11 strongest boundaries for 10 rows
    boundaries = sorted(
        sorted(
            candidates,
            key=lambda y: changes[y],
            reverse=True
        )[:11]
    )

    # Check that row spacing is consistent
    gaps = np.diff(boundaries)
    median_gap = np.median(gaps)

    if np.any(gaps < 0.65 * median_gap) or \
       np.any(gaps > 1.35 * median_gap):
        print("Uncertain row boundaries:", boundaries)
        continue

    # Step 4: Read each player's KDA
    preview = image.copy()

    # Create an empty list to store the extracted player information.
    players = []

    # Track the previous player's score to detect incorrect OCR results.
    previous_score = None

    # Locate the username column using the detected Performance Score position.
    name_x1 = max(0, score_x1 - int(width * 0.26))
    name_x2 = max(
        name_x1 + 1,
        score_x1 - int(width * 0.055)
    )

    for i in range(10):

        # Find the vertical coordinates for the current player's row.
        top = int(boundaries[i])
        bottom = int(boundaries[i + 1])

        # Add a small margin to avoid including row borders in OCR.
        margin = int((bottom - top) * 0.15)
        y1 = top + margin
        y2 = bottom - margin

        # Crop the current player's KDA from the original screenshot.
        kda = image[y1:y2, x1:x2]

        # Draw a green rectangle to show the KDA crop location.
        cv2.rectangle(
            preview,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Convert the KDA crop to grayscale for preprocessing.
        gray = cv2.cvtColor(kda, cv2.COLOR_BGR2GRAY)

        # Read the KDA using two thresholds to detect OCR disagreements.
        guesses = {}

        for threshold in [165, 190]:

            # Separate the bright text from the scoreboard background.
            _, binary = cv2.threshold(
                gray, threshold, 255, cv2.THRESH_BINARY
            )

            # Enlarge the text to improve character recognition.
            enlarged = cv2.resize(
                binary, None,
                fx=3, fy=3,
                interpolation=cv2.INTER_NEAREST
            )

            # Read only digits and slashes from the KDA image.
            results = reader.readtext(
                enlarged,
                allowlist="0123456789/",
                detail=1,
                min_size=5
            )

            # Combine detected characters into one KDA string.
            text = "".join(
                result[1] for result in results
            ).replace(" ", "")

            guesses[threshold] = text

        # Check whether each reading follows the expected KDA format.
        pattern = r"\d{1,2}/\d{1,2}/\d{1,2}"

        valid_165 = bool(re.fullmatch(pattern, guesses[165]))
        valid_190 = bool(re.fullmatch(pattern, guesses[190]))

        # Classify KDA results based on validity and agreement.
        if valid_165 and valid_190:
            if guesses[165] == guesses[190]:
                kda_result = f"{guesses[165]} [AGREED]"
            else:
                kda_result = (
                    f"NEEDS REVIEW "
                    f"({guesses[165]} vs {guesses[190]})"
                )

        elif valid_165:
            kda_result = f"{guesses[165]} [CHECK]"

        elif valid_190:
            kda_result = f"{guesses[190]} [CHECK]"

        else:
            kda_result = "OCR FAILED"

        # Crop the Performance Score using its detected column coordinates.
        score_crop = image[y1:y2, score_x1:score_x2]

        # Save diagnostic images for the final player's score.
        if i == 9:

            # Enlarge the original score crop without changing its colours.
            raw_enlarged = cv2.resize(
                score_crop,
                None,
                fx=5,
                fy=5,
                interpolation=cv2.INTER_NEAREST
            )

            # Save the unprocessed image to inspect the actual character.
            raw_path = debug / (
                f"{image_path.stem}_score_zero_raw.png"
            )

            cv2.imwrite(str(raw_path), raw_enlarged)

            # Convert the score crop to grayscale for threshold testing.
            zero_gray = cv2.cvtColor(
                score_crop,
                cv2.COLOR_BGR2GRAY
            )

            # Test two thresholds to compare how the zero appears.
            for threshold in [165, 190]:

                # Separate the bright digit from the coloured background.
                _, zero_binary = cv2.threshold(
                    zero_gray,
                    threshold,
                    255,
                    cv2.THRESH_BINARY
                )

                # Enlarge the binary image for easier inspection.
                zero_enlarged = cv2.resize(
                    zero_binary,
                    None,
                    fx=5,
                    fy=5,
                    interpolation=cv2.INTER_NEAREST
                )

                # Save the processed image with its threshold in the filename.
                output_path = debug / (
                    f"{image_path.stem}_score_zero_{threshold}.png"
                )

                cv2.imwrite(str(output_path), zero_enlarged)

            # Confirm the diagnostic images were successfully created.
            print(f"Zero-score debug images saved for {image_path.name}")

        # Draw a blue rectangle showing the Performance Score location.
        cv2.rectangle(
            preview,
            (score_x1, y1),
            (score_x2, y2),
            (255, 0, 0),
            2
        )

        # Convert the score image to grayscale before recognizing numbers.
        score_gray = cv2.cvtColor(
            score_crop, cv2.COLOR_BGR2GRAY
        )

        # Apply the threshold that worked best on our screenshots.
        _, score_binary = cv2.threshold(
            score_gray, 165, 255, cv2.THRESH_BINARY
        )

        # Enlarge the score characters for the first OCR attempt.
        score_enlarged = cv2.resize(
            score_binary, None,
            fx=3, fy=3,
            interpolation=cv2.INTER_NEAREST
        )

        # Attempt standard OCR on the player's Performance Score.
        score_results = reader.readtext(
            score_enlarged,
            allowlist="0123456789",
            detail=1,
            min_size=5
        )

        # Combine recognized digits into one score.
        score_text = "".join(
            result[1] for result in score_results
        ).strip()

        # Accept a score only when OCR returns one to three digits.
        if re.fullmatch(r"\d{1,3}", score_text):
            score_result = score_text

        else:
            # Retry with recognition-only OCR when text detection fails.
            score_result = "OCR FAILED"

            # Narrow the crop around the middle of the score column.
            crop_width = score_crop.shape[1]
            left = int(crop_width * 0.25)
            right = int(crop_width * 0.75)

            narrow_crop = score_crop[:, left:right]

            # Convert the narrower crop into grayscale for a second attempt.
            narrow_gray = cv2.cvtColor(
                narrow_crop, cv2.COLOR_BGR2GRAY
            )

            # Try multiple thresholds because faint single digits are difficult.
            for threshold in [190, 165, 140]:

                # Convert the narrower image to black-and-white.
                _, binary = cv2.threshold(
                    narrow_gray,
                    threshold,
                    255,
                    cv2.THRESH_BINARY
                )

                # Create a wide kernel to detect horizontal scoreboard lines.
                line_width = max(
                    10,
                    int(binary.shape[1] * 0.6)
                )

                horizontal_kernel = cv2.getStructuringElement(
                    cv2.MORPH_RECT,
                    (line_width, 1)
                )

                # Identify long horizontal lines without selecting small digits.
                horizontal_lines = cv2.morphologyEx(
                    binary,
                    cv2.MORPH_OPEN,
                    horizontal_kernel
                )

                # Remove the detected lines while preserving the score digits.
                clean_binary = cv2.subtract(
                    binary,
                    horizontal_lines
                )

                # Add padding so the OCR model sees the entire character.
                padded = cv2.copyMakeBorder(
                    clean_binary,
                    10, 10, 10, 10,
                    cv2.BORDER_CONSTANT,
                    value=0
                )

                # Enlarge the padded image before the recognition attempt.
                enlarged = cv2.resize(
                    padded, None,
                    fx=4, fy=4,
                    interpolation=cv2.INTER_NEAREST
                )

                # Skip text detection and recognize the cropped region directly.
                fallback = reader.recognize(
                    enlarged,
                    allowlist="0123456789",
                    detail=1
                )

                # Extract the recognized text if the model returned a result.
                fallback_text = (
                    fallback[0][1].strip()
                    if fallback else ""
                )

                # Accept valid fallback digits but mark them for verification.
                if re.fullmatch(r"\d{1,3}", fallback_text):
                    score_result = f"{fallback_text} [CHECK]"
                    break


        # Extract the numeric portion of the Performance Score result.
        score_match = re.fullmatch(
            r"(\d{1,3})(?: \[CHECK\])?",
            score_result
        )

        # Validate the score against the previous player's score.
        if score_match:
            numeric_score = int(score_match.group(1))

            # Flag scores that violate the scoreboard's descending order.
            if (
                previous_score is not None
                and numeric_score > previous_score
            ):
                score_result = (
                    f"NEEDS REVIEW ({numeric_score}, "
                    f"previous score: {previous_score})"
                )

            else:
                # Save valid-looking scores for comparison with the next row.
                previous_score = numeric_score

        # Crop the username column using the current player's row coordinates.
        name_crop = image[y1:y2, name_x1:name_x2]

        # Draw a yellow rectangle around the username for debugging.
        cv2.rectangle(
            preview,
            (name_x1, y1),
            (name_x2, y2),
            (0, 255, 255),
            2
        )

        # Run OCR on the username without restricting allowed characters.
        name_results = reader.readtext(
            name_crop,
            detail=1,
            min_size=5
        )

        # Sort detected text from left to right to preserve username order.
        name_results = sorted(
            name_results,
            key=lambda result: min(
                point[0] for point in result[0]
            )
        )

        # Combine recognized words into the player's username.
        username = " ".join(
            result[1] for result in name_results
        ).strip()

        # Mark missing usernames instead of returning an empty string.
        if not username:
            username = "UNKNOWN [CHECK]"


        # Choose a KDA only when at least one threshold returned a valid result.
        if valid_165 and valid_190:

            # Avoid accepting a KDA when the two thresholds disagree.
            if guesses[165] != guesses[190]:
                chosen_kda = None
                kda_status = "NEEDS_REVIEW"

            else:
                chosen_kda = guesses[165]
                kda_status = "AGREED"

        elif valid_165:
            # Mark a reading for review when only threshold 165 worked.
            chosen_kda = guesses[165]
            kda_status = "CHECK"

        elif valid_190:
            # Mark a reading for review when only threshold 190 worked.
            chosen_kda = guesses[190]
            kda_status = "CHECK"

        else:
            # Leave missing statistics empty instead of guessing their values.
            chosen_kda = None
            kda_status = "OCR_FAILED"

        # Split a recognized KDA into three separate integer values.
        if chosen_kda is not None:
            kills, deaths, assists = map(
                int, chosen_kda.split("/")
            )

        else:
            # Store unknown statistics as None until they are verified.
            kills = None
            deaths = None
            assists = None

        # Extract the numeric score only when validation has accepted it.
        score_match = re.fullmatch(
            r"(\d{1,3})(?: \[CHECK\])?",
            score_result
        )

        if score_match:
            performance_score = int(score_match.group(1))

        else:
            # Do not store incorrect or conflicting Performance Scores.
            performance_score = None

        # Record whether the Performance Score needs additional checking.
        if performance_score is None:
            score_status = "NEEDS_REVIEW"

        elif score_result.endswith("[CHECK]"):
            score_status = "CHECK"

        else:
            score_status = "OK"

        # Store the extracted statistics and their verification statuses.
        player = {
            "username": username,
            "performance_score": performance_score,
            "kills": kills,
            "deaths": deaths,
            "assists": assists,
            "kda_status": kda_status,
            "score_status": score_status
        }

        # Find a background area between the username and score columns.
        sample_x = (name_x2 + score_x1) // 2
        sample_y = (y1 + y2) // 2

        # Extract a small patch of the player's row background.
        sample = image[
            max(0, sample_y - 5):min(height, sample_y + 6),
            max(0, sample_x - 8):min(width, sample_x + 9)
        ]

        # Calculate the median colour to reduce individual pixel noise.
        blue, green, red = np.median(sample, axis=(0, 1))

        # Identify red and blue teams by comparing colour channels.
        if red - green >= 12:
            team = "RED"

        elif green - red >= 15:
            team = "BLUE"

        else:
            # Leave grey or uncertain backgrounds unclassified.
            team = None

        # Save the detected team and its identification status.
        player["team"] = team
        player["team_status"] = (
            "COLOUR" if team is not None else "UNKNOWN"
        )

        # Draw a small white box showing where colour was sampled.
        cv2.rectangle(
            preview,
            (sample_x - 8, sample_y - 5),
            (sample_x + 8, sample_y + 5),
            (255, 255, 255),
            1
        )

        # Add the current player dictionary to our screenshot's player list.
        players.append(player)

        # Display the player number and recognized username together.
        print(f"\nPlayer {i + 1}: {username}")
        print(f"  KDA: {kda_result}")
        print(f"  Performance Score: {score_result}")

    # Count players successfully assigned to each team.
    red_count = sum(
        player["team"] == "RED" for player in players
    )

    blue_count = sum(
        player["team"] == "BLUE" for player in players
    )

    # Collect players whose background colour was unclear.
    unknown_players = [
        player for player in players
        if player["team"] is None
    ]

    # Infer one missing team only when the other nine are identified.
    if len(unknown_players) == 1:

        # Assign the missing blue player when red already has five.
        if red_count == 5 and blue_count == 4:
            unknown_players[0]["team"] = "BLUE"
            unknown_players[0]["team_status"] = "INFERRED"

        # Assign the missing red player when blue already has five.
        elif red_count == 4 and blue_count == 5:
            unknown_players[0]["team"] = "RED"
            unknown_players[0]["team_status"] = "INFERRED"

    # Print every player's team after resolving uncertain assignments.
    print("\nTEAM ASSIGNMENTS")
    print("----------------------------")

    for player in players:
        print(
            f"{player['username']}: "
            f"{player['team'] or 'UNKNOWN'} "
            f"[{player['team_status']}]"
        )

    # Create a JSON filename using the current screenshot's name.
    json_path = debug / f"{image_path.stem}_players.json"

    # Save all 10 player dictionaries in a readable JSON format.
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(players, file, indent=4, ensure_ascii=False)

    # Confirm where the structured player data was saved.
    print(f"Player data saved: {json_path}")

    output = debug / f"{image_path.stem}_boxes.png"
    cv2.imwrite(str(output), preview)
    print(f"Debug saved: {output}")