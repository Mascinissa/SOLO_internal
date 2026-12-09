
from collections import defaultdict
from random import Random
from zipfile import ZipFile
import json
from tqdm.auto import tqdm


def load_annotations_from_zip(zip_path, program_names=None):
    """
    Load annotations from a ZIP archive.

    For each program folder:
      - Prefer <program>_annotations.json if present.
      - Otherwise fall back to <program>_explored_schedules.json and extract
        the 'program_annotation' field.

    Args:
        zip_path: Path to the ZIP file.
        program_names: Optional list of program folder names to load.

    Returns:
        A dict mapping program name -> parsed annotation content.
    """
    result = {}
    allowed = set(program_names) if program_names is not None else None

    with ZipFile(zip_path, "r") as zf:
        for name in tqdm(zf.namelist()):
            if name.endswith("/"):
                continue

            parts = name.split("/", 1)
            if len(parts) != 2:
                continue  # skip files not inside a top-level program folder

            program_name, filename = parts
            if allowed is not None and program_name not in allowed:
                continue

            if filename == f"{program_name}_annotations.json":
                with zf.open(name) as f:
                    result[program_name] = json.load(f)

            elif (
                filename == f"{program_name}_explored_schedules.json"
                and program_name not in result
            ):
                with zf.open(name) as f:
                    data = json.load(f)
                result[program_name] = data.get("program_annotation")

    return result


