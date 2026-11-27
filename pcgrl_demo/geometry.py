"""Exact four-neighbor shortest-path diameter and one realizing path."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from .catalog import CELLS, SIZE


BITS = tuple(1 << i for i in range(CELLS))
ALL = (1 << CELLS) - 1
NOT_LEFT = ALL ^ sum(BITS[::SIZE])
NOT_RIGHT = ALL ^ sum(BITS[SIZE - 1::SIZE])
NEIGHBORS = tuple(tuple(ny * SIZE + nx for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1))
                        if 0 <= nx < SIZE and 0 <= ny < SIZE)
                  for y in range(SIZE) for x in range(SIZE))


@dataclass(frozen=True)
class Geometry:
    regions: int
    diameter: int
    labels: tuple[int, ...]
    path_xy: tuple[tuple[int, int], ...]


def sweep(free, source):
    level = seen = source
    distance = 0
    while True:
        adjacent = ((level & NOT_LEFT) >> 1) | ((level & NOT_RIGHT) << 1) | (level >> SIZE) | (level << SIZE)
        following = adjacent & free & ~seen
        if not following:
            return distance, level, seen
        level = following
        seen |= level
        distance += 1


def shortest_path(free, source, target):
    parents = {source: None}
    pending = deque([source])
    while target not in parents:
        cell = pending.popleft()
        for neighbor in NEIGHBORS[cell]:
            if BITS[neighbor] & free and neighbor not in parents:
                pending.append(neighbor)
                parents[neighbor] = cell
    coordinates = []
    cell = target
    while cell is not None:
        y, x = divmod(cell, SIZE)
        coordinates.append((x, y))
        cell = parents[cell]
    return tuple(reversed(coordinates))


@lru_cache(maxsize=256)
def exact_geometry(map_bytes):
    """All free cells are BFS origins. Use the largest finite distance across components."""
    free = sum(BITS[i] for i, value in enumerate(map_bytes) if value == 0)
    labels = [-1] * CELLS
    remaining = free
    regions = 0
    while remaining:
        _, _, component = sweep(free, remaining & -remaining)
        remaining ^= component
        while component:
            bit = component & -component
            labels[bit.bit_length() - 1] = regions
            component ^= bit
        regions += 1

    diameter = -1
    endpoints = None
    remaining = free
    while remaining:
        source = remaining & -remaining
        remaining ^= source
        distance, farthest, _ = sweep(free, source)
        if distance > diameter:
            diameter = distance
            endpoints = source.bit_length() - 1, (farthest & -farthest).bit_length() - 1
    path = shortest_path(free, *endpoints) if endpoints is not None else ()
    return Geometry(regions, max(diameter, 0), tuple(labels), path)
