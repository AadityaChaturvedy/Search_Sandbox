from __future__ import annotations

import heapq
from collections import deque
from typing import Deque, Generic, Iterable, List, Optional, Tuple, TypeVar

T = TypeVar("T")


class Queue(Generic[T]):
    """FIFO queue for BFS and level-order traversals."""

    def __init__(self, items: Optional[Iterable[T]] = None) -> None:
        self._data: Deque[T] = deque(items or [])

    def enqueue(self, item: T) -> None:
        self._data.append(item)

    def dequeue(self) -> T:
        if not self._data:
            raise IndexError("dequeue from empty Queue")
        return self._data.popleft()

    def peek(self) -> T:
        if not self._data:
            raise IndexError("peek from empty Queue")
        return self._data[0]

    def is_empty(self) -> bool:
        return len(self._data) == 0

    def __len__(self) -> int:
        return len(self._data)


class Stack(Generic[T]):
    """LIFO stack for DFS and depth-limited search."""

    def __init__(self, items: Optional[Iterable[T]] = None) -> None:
        self._data: List[T] = list(items or [])

    def push(self, item: T) -> None:
        self._data.append(item)

    def pop(self) -> T:
        if not self._data:
            raise IndexError("pop from empty Stack")
        return self._data.pop()

    def peek(self) -> T:
        if not self._data:
            raise IndexError("peek from empty Stack")
        return self._data[-1]

    def is_empty(self) -> bool:
        return len(self._data) == 0

    def __len__(self) -> int:
        return len(self._data)


class PriorityQueue(Generic[T]):
    """Min-priority queue with stable tie-breaking for Best-First and A*."""

    def __init__(self) -> None:
        self._heap: List[Tuple[float, int, T]] = []
        self._counter = 0

    def push(self, item: T, priority: float) -> None:
        heapq.heappush(self._heap, (priority, self._counter, item))
        self._counter += 1

    def pop(self) -> T:
        if not self._heap:
            raise IndexError("pop from empty PriorityQueue")
        return heapq.heappop(self._heap)[2]

    def pop_with_priority(self) -> Tuple[T, float]:
        if not self._heap:
            raise IndexError("pop from empty PriorityQueue")
        priority, _, item = heapq.heappop(self._heap)
        return item, priority

    def peek(self) -> T:
        if not self._heap:
            raise IndexError("peek from empty PriorityQueue")
        return self._heap[0][2]

    def is_empty(self) -> bool:
        return len(self._heap) == 0

    def __len__(self) -> int:
        return len(self._heap)
