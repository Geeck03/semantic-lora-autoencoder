"""Metrics collection and reporting."""

import numpy as np
from collections import defaultdict


class MetricsCollector:
    """Collects and tracks metrics."""
    
    def __init__(self):
        self.metrics = defaultdict(list)
    
    def record(self, metric_name, value):
        """Record a metric value."""
        self.metrics[metric_name].append(value)
    
    def get_stats(self, metric_name):
        """Get statistics for a metric."""
        values = self.metrics[metric_name]
        if not values:
            return None
        
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'count': len(values)
        }
    
    def summary(self):
        """Get summary of all metrics."""
        summary = {}
        for metric_name in self.metrics:
            summary[metric_name] = self.get_stats(metric_name)
        return summary
    
    def reset(self):
        """Reset all metrics."""
        self.metrics.clear()
