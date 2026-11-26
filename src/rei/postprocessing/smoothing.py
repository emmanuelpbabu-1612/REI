def smooth_predictions(
    predictions: list[bool],
    window_size: int = 3,
) -> list[bool]:
    # Apply a centred majority filter to frame-level predictions.

    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("Window size must be a positive odd integer.")

    if not predictions:
        return []

    radius = window_size // 2
    smoothed = []

    for index in range(len(predictions)):
        start = max(0, index - radius)
        end = min(len(predictions), index + radius + 1)

        window = predictions[start:end]
        speech_count = sum(bool(value) for value in window)

        smoothed.append(speech_count > len(window) / 2)

    return smoothed
