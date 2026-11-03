"""Adapt the existing installed-module observer to two full-Graph entries."""


def installed_metadata(solution, side):
    from mlp_block_dispatch.solution import Solution as InstalledCombination
    return InstalledCombination.metadata.fget(solution)
