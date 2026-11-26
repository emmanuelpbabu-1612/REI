def apply_hangover(
    predictions: list[bool],
    hangover_frames: int = 3,
) -> list[bool]:
    # Extend speech activity across short gaps after detected speech.

    if hangover_frames < 0:
        raise ValueError("Hangover frames cannot be negative.")

    result = []
    remaining = 0

    for prediction in predictions:
        if prediction:
            result.append(True)
            remaining = hangover_frames
        elif remaining > 0:
            result.append(True)
            remaining -= 1
        else:
            result.append(False)

    return result
