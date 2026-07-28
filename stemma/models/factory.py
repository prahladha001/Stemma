"""Construct a Benchmark registry from a benchmark YAML config."""


def create_benchmark(config, accelerator=None):
    from stemma.models.registry import Benchmark

    return Benchmark(config, accelerator=accelerator)
