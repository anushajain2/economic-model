"""The trial archive on disk: one folder for each sample, person's answer and attempt."""

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel

from trials.grading.queue import Queue
from trials.models import Attempt, Grade, HumanBaseline, WorkSample


class Archive:
    """samples/, baselines/ and attempts/ hold a record and its files. grades/ holds grades."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    # --- records with files ---

    def save(
        self, record: WorkSample | HumanBaseline | Attempt, files: Mapping[str, bytes | str] = {}
    ) -> None:
        place = self._place(record) / record.id
        (place / "files").mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            path = (place / "files" / name).resolve()
            if not path.is_relative_to((place / "files").resolve()):
                raise ValueError(f"{name} isn't a safe file name")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.encode() if isinstance(data, str) else data)
        (place / "record.json").write_text(record.model_dump_json(indent=2) + "\n")

    def _place(self, record: BaseModel) -> Path:
        names = {WorkSample: "samples", HumanBaseline: "baselines", Attempt: "attempts"}
        return self.folder / names[type(record)]

    def _all[T: BaseModel](self, kind: str, shape: type[T]) -> list[T]:
        paths = sorted((self.folder / kind).glob("*/record.json"))
        return [shape.model_validate_json(path.read_text()) for path in paths]

    def samples(self, status: str | None = None) -> list[WorkSample]:
        found = self._all("samples", WorkSample)
        return [one for one in found if status is None or one.status == status]

    def baselines(self) -> list[HumanBaseline]:
        return self._all("baselines", HumanBaseline)

    def attempts(self) -> list[Attempt]:
        return self._all("attempts", Attempt)

    def files(self, kind: str, name: str) -> dict[str, bytes]:
        place = self.folder / kind / name / "files"
        paths = sorted(path for path in place.rglob("*") if path.is_file())
        return {path.relative_to(place).as_posix(): path.read_bytes() for path in paths}

    def texts(self, kind: str, name: str) -> dict[str, str]:
        """Files as text. Anything else is only described."""
        return {one: as_text(data) for one, data in self.files(kind, name).items()}

    # --- grades ---

    def add_grade(self, grade: Grade) -> None:
        place = self.folder / "grades"
        place.mkdir(parents=True, exist_ok=True)
        path = place / f"{grade.target_id}.{grade.grader_kind}.{grade.grader_id}.json"
        path.write_text(grade.model_dump_json(indent=2) + "\n")

    def grades(self) -> list[Grade]:
        paths = sorted((self.folder / "grades").glob("*.json"))
        return [Grade.model_validate_json(path.read_text()) for path in paths]

    # --- outputs waiting to be graded ---

    def contents(self) -> dict[str, dict[str, str]]:
        made = {one.id: self.texts("attempts", one.id) for one in self.attempts()}
        return made | {one.id: self.texts("baselines", one.id) for one in self.baselines()}


def as_text(data: bytes) -> str:
    try:
        return data.decode()
    except UnicodeDecodeError:
        return f"[a file that isn't text, {len(data)} bytes]"


def still_to_grade(
    queue: Queue, grades: list[Grade], grader: str, kind: str, only: set[str] | None
) -> list[str]:
    """Item ids this grader hasn't done. only: attempts to grade; people's answers always count."""
    done = {one.target_id for one in grades if (one.grader_id, one.grader_kind) == (grader, kind)}
    return [
        item.id
        for item in queue.items
        if queue.targets[item.id] not in done
        and (only is None or item.id in queue.controls or queue.targets[item.id] in only)
    ]
