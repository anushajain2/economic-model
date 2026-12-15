"""A page where a person grades outputs without knowing who made them."""

from html import escape

from pydantic import ValidationError

from trials.archive import Archive, still_to_grade
from trials.grading.queue import Queue
from trials.local_app import Form, files, form, page
from trials.models import Grade

_RATINGS = {
    "as_is": "Usable as it is",
    "small_fixes": "Usable after small fixes",
    "major_rework": "Needs major rework",
    "failed": "No use: I would start again",
}


class Grading:
    """only: attempts this person should grade. People's answers are always included."""

    def __init__(self, archive: Archive, queue: Queue, grader: str, only: set[str]) -> None:
        self.archive, self.queue, self.grader, self.only = archive, queue, grader, only
        self.items = {item.id: item for item in queue.items}

    def _waiting(self) -> list[str]:
        return still_to_grade(self.queue, self.archive.grades(), self.grader, "human", self.only)

    def show(self, token: str) -> str:
        waiting = self._waiting()
        if not waiting:
            return page("Nothing left to grade", "<p>Thank you. You have graded everything.</p>")
        item = self.items[waiting[0]]
        choices = "".join(
            f'<label><input type="radio" name="rating" value="{code}" required> {words}</label>'
            for code, words in _RATINGS.items()
        )
        questions = (
            f'<input type="hidden" name="item" value="{item.id}">'
            f"<fieldset><legend>How good is it?</legend>{choices}</fieldset>"
            '<label>Minutes to check it <input name="check_minutes" type="number" min="0" '
            'step="any" required></label>'
            "<label>Minutes to fix it (0 if you would use it as it is or start again) "
            '<input name="fix_minutes" type="number" min="0" step="any" required></label>'
            '<label>Why <input name="note" size="60"></label><button>Save</button>'
        )
        body = (
            f"<p>{len(waiting)} left.</p><h2>Request</h2><pre>{escape(item.work_order)}</pre>"
            + files("Files they were given", self.archive.texts("samples", item.sample_id))
            + f"<h2>What good work looks like</h2><pre>{escape(item.grading_guide)}</pre>"
            + files("What was handed in", dict(item.files))
        )
        return page("Grade a piece of work", body + form(questions, token))

    def save(self, sent: Form) -> str:
        if sent.get("item") not in self._waiting():
            return "That item is no longer waiting."
        try:
            grade = Grade.model_validate(
                {
                    "target_id": self.queue.targets[sent["item"]],
                    "grader_id": self.grader,
                    "grader_kind": "human",
                    "rating": sent.get("rating"),
                    "check_minutes": sent.get("check_minutes"),
                    "fix_minutes": sent.get("fix_minutes"),
                    "note": sent.get("note", ""),
                }
            )
        except ValidationError:
            return "Choose a rating and give both times in minutes."
        self.archive.add_grade(grade)
        return ""
