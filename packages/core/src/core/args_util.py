import argparse
from pathlib import Path

def existing_file(path_str: str) -> Path:
    """Validate that path exists and is a file, then return Path object."""
    path = Path(path_str)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"File does not exist: {path}")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Not a file: {path}")
    return path

def existing_dir(path_str: str) -> Path:
    """Validate that path exists and is a directory, then return Path object."""
    path = Path(path_str)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"Directory does not exist: {path}")
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Not a directory: {path}")
    return path

def create_dir_if_not_existing(path_str: str) -> Path:
    """Validate or create a directory path for argparse."""
    path = Path(path_str).expanduser().resolve()

    # If the directory doesn’t exist, create it
    if not path.exists():
        try:
            path.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise argparse.ArgumentTypeError(f"Failed to create directory: {path} ({e})")

    # If it exists but isn't a directory, raise an error
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Path exists but is not a directory: {path}")

    return path