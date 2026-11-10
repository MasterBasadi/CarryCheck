import cv2
import easyocr
import numpy as np
import re
from scipy.signal import find_peaks


# Store the OCR reader so we only initialize the model once.
reader = None


def inspect_scoreboard(image_bytes):
    global reader

    # Convert the uploaded image bytes into a NumPy array.
    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    # Decode the image into OpenCV's standard BGR format.
    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    # Reject files that OpenCV cannot decode.
    if image is None:
        raise ValueError("Could not decode screenshot.")

    # Initialize EasyOCR once and reuse the model for future requests.
    if reader is None:
        reader = easyocr.Reader(['en'], gpu=False)

    # Read text from the uploaded image without processing player statistics yet.
    detected = reader.readtext(
        image,
        detail=0
    )

    # Normalize detected text so capitalization and spaces do not matter.
    normalized = [
        re.sub(r"[^A-Z]", "", text.upper())
        for text in detected
    ]

    # Check whether the expected Valorant scoreboard headings are present.
    has_kda = any(
        text == "KDA" for text in normalized
    )

    has_performance = any(
        "PERFORMANCE" in text for text in normalized
    )

    has_sorted = any(
        "INDIVIDUALLY" in text for text in normalized
    )

    # Require all three headings before treating the image as a scoreboard.
    is_scoreboard = (
        has_kda
        and has_performance
        and has_sorted
    )

    # Return the recognition result for the Discord command.
    return {
        "valid": is_scoreboard,
        "kda_found": has_kda,
        "performance_found": has_performance,
        "sorted_found": has_sorted
    }

def extract_players(image_bytes):
    global reader

    # Convert the uploaded image bytes into an OpenCV image.
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    # Reject screenshots that OpenCV fails to decode.
    if image is None:
        raise ValueError("Could not decode screenshot.")

    # Load the OCR model only once to reduce repeated initialization time.
    if reader is None:
        reader = easyocr.Reader(["en"], gpu=False)

    # Read the screenshot dimensions and locate its column headings.
    height, width = image.shape[:2]
    detected = reader.readtext(image)

    kda_header = None
    score_header = None

    # Search the detected text for the KDA and Performance Score headings.
    for box, text, confidence in detected:
        clean = re.sub(r"[^A-Z]", "", text.upper())

        if clean == "KDA":
            kda_header = box

        if "PERFORMANCE" in clean:
            score_header = box

    # Reject screenshots whose required scoreboard columns are missing.
    if kda_header is None or score_header is None:
        raise ValueError("Scoreboard columns not found.")

    # Calculate the position and width of the KDA column.
    header = np.array(kda_header)

    center_x = int(header[:, 0].mean())
    header_bottom = int(header[:, 1].max())
    header_width = int(np.ptp(header[:, 0]))
    header_height = int(np.ptp(header[:, 1]))

    half_width = max(35, int(header_width * 2.3))

    x1 = max(0, center_x - half_width)
    x2 = min(width, center_x + half_width)

    # Calculate the position and width of the Performance Score column.
    score_box = np.array(score_header)
    score_center = int(score_box[:, 0].mean())

    score_half_width = max(30, int(width * 0.035))

    score_x1 = max(0, score_center - score_half_width)
    score_x2 = min(width, score_center + score_half_width)

    # Estimate the username column using the Performance Score position.
    name_x1 = max(0, score_x1 - int(width * 0.26))
    name_x2 = max(
        name_x1 + 1,
        score_x1 - int(width * 0.055)
    )

    # Analyze vertical colour changes to find horizontal scoreboard borders.
    colors = np.median(
        image[:, x1:x2].astype(np.float32),
        axis=1
    )

    changes = np.linalg.norm(
        np.diff(colors, axis=0),
        axis=1
    )

    # Identify strong horizontal boundaries in the scoreboard region.
    peaks, _ = find_peaks(
        changes,
        distance=max(12, int(header_height * 2.2)),
        prominence=7
    )

    lower = header_bottom + 4
    upper = min(height - 2, header_bottom + int(height * 0.55))

    candidates = sorted(
        int(y) for y in peaks
        if lower <= y <= upper
    )

    # Estimate player row spacing from nearby horizontal boundaries.
    gaps = np.diff(candidates)

    reasonable_gaps = [
        int(gap) for gap in gaps
        if height * 0.025 <= gap <= height * 0.075
    ]

    # Reject screenshots when row spacing cannot be estimated reliably.
    if len(reasonable_gaps) < 4:
        raise ValueError("Could not determine player row spacing.")

    row_spacing = int(round(np.median(reasonable_gaps)))

    # Find the first player boundary underneath the scoreboard heading.
    expected_first = header_bottom + max(
        5, int(header_height * 0.8)
    )

    nearby = [
        y for y in candidates
        if header_bottom < y < header_bottom + 2 * row_spacing
    ]

    # Stop processing if no suitable first player boundary was detected.
    if not nearby:
        raise ValueError("First player row not found.")

    first_boundary = min(
        nearby,
        key=lambda y: abs(y - expected_first)
    )

    # Correct the first boundary when an earlier row border was missed.
    while first_boundary - row_spacing > header_bottom + 3:
        first_boundary -= row_spacing

    # Reconstruct the eleven boundaries surrounding ten player rows.
    boundaries = [
        first_boundary + i * row_spacing
        for i in range(11)
    ]

    # Reject screenshots when the estimated rows extend beyond the image.
    if boundaries[-1] >= height:
        raise ValueError("Player rows extend beyond screenshot.")

    # Prepare player storage and track the previous Performance Score.
    players = []
    previous_score = None

    for i in range(10):

        # Calculate the current player's row and exclude its coloured borders.
        top = boundaries[i]
        bottom = boundaries[i + 1]

        margin = int((bottom - top) * 0.15)

        y1 = top + margin
        y2 = bottom - margin

        # Crop the player's KDA and convert the text to grayscale.
        kda_crop = image[y1:y2, x1:x2]
        gray = cv2.cvtColor(kda_crop, cv2.COLOR_BGR2GRAY)

        # Compare two thresholds to detect uncertain KDA readings.
        guesses = {}

        for threshold in [165, 190]:

            # Convert bright KDA characters into a black-and-white image.
            _, binary = cv2.threshold(
                gray, threshold, 255, cv2.THRESH_BINARY
            )

            # Enlarge the characters before passing them to EasyOCR.
            enlarged = cv2.resize(
                binary, None,
                fx=3, fy=3,
                interpolation=cv2.INTER_NEAREST
            )

            # Recognize only digits and slashes in the KDA column.
            results = reader.readtext(
                enlarged,
                allowlist="0123456789/",
                detail=1,
                min_size=5
            )

            # Combine recognized characters into a single KDA value.
            guesses[threshold] = "".join(
                result[1] for result in results
            ).replace(" ", "")

        # Validate both KDA readings before accepting their statistics.
        pattern = r"\d{1,2}/\d{1,2}/\d{1,2}"

        valid_165 = bool(re.fullmatch(pattern, guesses[165]))
        valid_190 = bool(re.fullmatch(pattern, guesses[190]))

        # Accept matching OCR readings and flag conflicting results.
        if valid_165 and valid_190:
            if guesses[165] == guesses[190]:
                chosen_kda = guesses[165]
                kda_status = "AGREED"
            else:
                chosen_kda = None
                kda_status = "NEEDS_REVIEW"

        elif valid_165 or valid_190:
            chosen_kda = guesses[165] if valid_165 else guesses[190]
            kda_status = "CHECK"

        else:
            chosen_kda = None
            kda_status = "OCR_FAILED"

        # Convert a recognized KDA into separate kill, death, and assist values.
        if chosen_kda is not None:
            kills, deaths, assists = map(
                int, chosen_kda.split("/")
            )
        else:
            kills = deaths = assists = None

        # Crop and preprocess the player's Performance Score.
        score_crop = image[y1:y2, score_x1:score_x2]

        score_gray = cv2.cvtColor(
            score_crop,
            cv2.COLOR_BGR2GRAY
        )

        _, score_binary = cv2.threshold(
            score_gray, 165, 255, cv2.THRESH_BINARY
        )

        score_enlarged = cv2.resize(
            score_binary, None,
            fx=3, fy=3,
            interpolation=cv2.INTER_NEAREST
        )

        # Read the Performance Score using digit-only recognition.
        score_results = reader.readtext(
            score_enlarged,
            allowlist="0123456789",
            detail=1,
            min_size=5
        )

        score_text = "".join(
            result[1] for result in score_results
        ).strip()

        # Accept numeric scores only when they respect descending order.
        if re.fullmatch(r"\d{1,3}", score_text):
            numeric_score = int(score_text)

            if (
                previous_score is None
                or numeric_score <= previous_score
            ):
                performance_score = numeric_score
                score_status = "OK"
                previous_score = numeric_score
            else:
                performance_score = None
                score_status = "NEEDS_REVIEW"

        else:
            # Keep unreadable scores empty rather than guessing zero.
            performance_score = None
            score_status = "NEEDS_REVIEW"

        # Crop the username area and recognize its text.
        name_crop = image[y1:y2, name_x1:name_x2]

        name_results = reader.readtext(
            name_crop,
            detail=1,
            min_size=5
        )

        # Sort recognized username fragments from left to right.
        name_results = sorted(
            name_results,
            key=lambda result: min(
                point[0] for point in result[0]
            )
        )

        username = " ".join(
            result[1] for result in name_results
        ).strip()

        # Use a placeholder when the username cannot be recognized.
        if not username:
            username = "UNKNOWN"

        # Sample an empty area of the player row to identify its team colour.
        sample_x = (name_x2 + score_x1) // 2
        sample_y = (y1 + y2) // 2

        sample = image[
            max(0, sample_y - 5):min(height, sample_y + 6),
            max(0, sample_x - 8):min(width, sample_x + 9)
        ]

        blue, green, red = np.median(sample, axis=(0, 1))

        # Classify reddish and teal backgrounds as RED and BLUE teams.
        if red - green >= 12:
            team = "RED"
        elif green - red >= 15:
            team = "BLUE"
        else:
            team = None

        # Store the extracted player statistics and their verification statuses.
        players.append({
            "username": username,
            "performance_score": performance_score,
            "kills": kills,
            "deaths": deaths,
            "assists": assists,
            "kda_status": kda_status,
            "score_status": score_status,
            "team": team,
            "team_status": "COLOUR" if team else "UNKNOWN"
        })

    # Count detected teams and find any player hidden by the grey highlight.
    red_count = sum(p["team"] == "RED" for p in players)
    blue_count = sum(p["team"] == "BLUE" for p in players)

    unknown_players = [
        p for p in players if p["team"] is None
    ]

    # Infer one missing team only when the other nine assignments are clear.
    if len(unknown_players) == 1:

        if red_count == 5 and blue_count == 4:
            unknown_players[0]["team"] = "BLUE"
            unknown_players[0]["team_status"] = "INFERRED"

        elif red_count == 4 and blue_count == 5:
            unknown_players[0]["team"] = "RED"
            unknown_players[0]["team_status"] = "INFERRED"

    # Return the extracted players without writing files to disk.
    return players