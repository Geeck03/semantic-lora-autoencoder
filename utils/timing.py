"""Timing utilities for performance measurement."""

import time
from contextlib import contextmanager
import logging


class Timer:
    """Simple timer for measuring execution time."""
    
    def __init__(self, name="Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.time()
        elapsed = self.elapsed_ms
        logging.info(f"{self.name} took {elapsed:.2f}ms")
    
    @property
    def elapsed_ms(self):
        """Get elapsed time in milliseconds."""
        if self.start_time is None:
            return 0
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000


@contextmanager
def timed(name="Operation"):
    """Context manager for timing code blocks."""
    timer = Timer(name)
    with timer:
        yield timer
