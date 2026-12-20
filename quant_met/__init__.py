try:
    from . import quant_met_core as core
except ImportError as e:
    raise ImportError(
        "Failed to import the compiled C++ core. Ensure the project was "
        "installed using 'pip install -e .'"
    ) from e

__all__ = ["core"]
