"""Write the JSON schemas that describe Ripple's data files."""

import json
from pathlib import Path

from pydantic import BaseModel
from ripple_engine.types import Meta

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS: dict[str, type[BaseModel]] = {"schemas/meta.schema.json": Meta}


def render(model: type[BaseModel]) -> str:
    """The model's JSON schema, formatted the same way every time."""
    return json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    for relative_path, model in SCHEMAS.items():
        (ROOT / relative_path).write_text(render(model))
