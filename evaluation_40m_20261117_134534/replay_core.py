"""Decode the stored discrete actions without an environment or a policy."""
import numpy as np


def occupancy_frames(initial, actions, cursors_xy, representation):
    """Frame t is the map immediately before action t. Frame N is terminal."""
    frames = np.empty((len(actions) + 1, 14, 14), dtype=np.uint8)
    frames[0] = initial
    current = frames[0].copy()
    for i, a in enumerate(actions.tolist()):
        if representation == "wide":
            y, x = divmod(a // 2, 14)
            current[y, x] = a % 2
        elif representation == "narrow" and a > 0:
            x, y = cursors_xy[i]
            current[y, x] = a - 1
        elif representation == "turtle" and a >= 4:
            x, y = cursors_xy[i]
            current[y, x] = a - 4
        frames[i+1] = current
    return frames


def observation_of(profile, board, cursor):
    """Independent preprocessing for direct CPU spot checks on saved frames."""
    if profile == "wide_cnn2":
        frame = np.pad(board, 7, constant_values=1)
    elif profile == "wide_fullyconv2":
        frame = board
    else:
        x, y = cursor
        frame = np.pad(board, 14, constant_values=1)[y:y+28, x:x+28]
    return frame.astype(np.float32, copy=True)[None, :, :]
