from collections import Counter

def update_locked_count(locked, recent, up_frames):  
    """
    Update the locked seat count for a table using a 10-second memory (deque).

    Args:
        locked (int): The currently locked (displayed) count.
        recent (deque): Recent per-frame counts, oldest to newest.
        up_frames (int): Number of newest frames representing the 2-second window for increases.

    Returns:
        int: The new locked count.
    """

    # 1. Going up:
    # Look at the newest `up_frames` (2 seconds) only.
    # Find the count that appears most often (mode).
    steady = Counter(list(recent)[-up_frames:]).most_common(1)[0][0]
    if steady > locked:
        return steady

    # 2. Going down:
    # Look at all 10 seconds.
    # Only lower the count if the table NEVER reached the locked count
    # during the entire memory window.
    highest = max(recent)
    if highest < locked:
        return highest

    return locked
