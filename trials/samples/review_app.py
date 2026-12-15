"""A page where a person approves or rejects draft samples."""

from html import escape

from trials.archive import Archive
from trials.local_app import Form, files, form, page
from trials.samples.builder import decide

_QUESTIONS = """<p>Approve it only if all three are true:</p><ol>
<li>Someone in this job could really be handed this.</li>
<li>The files contain everything needed to do it.</li>
<li>The grading guide is right, and fair to different good answers.</li></ol>"""


class Review:
    def __init__(self, archive: Archive, reviewer: str) -> None:
        self.archive, self.reviewer = archive, reviewer

    def show(self, token: str) -> str:
        waiting = self.archive.samples("draft")
        if not waiting:
            return page("Nothing left to review", "<p>Every sample has a decision.</p>")
        sample = waiting[0]
        body = (
            f"<p>{len(waiting)} left. Task: {escape(', '.join(sample.task_ids))}, "
            f"job: {escape(', '.join(sample.occupations))}.</p>"
            f"<h2>Request</h2><pre>{escape(sample.work_order)}</pre>"
            + files("Files", self.archive.texts("samples", sample.id))
            + f"<h2>Grading guide</h2><pre>{escape(sample.grading_guide)}</pre>"
        )
        choice = (
            f'{_QUESTIONS}<input type="hidden" name="sample" value="{escape(sample.id)}">'
            '<label>Note <input name="note" size="60"></label>'
            '<button name="decision" value="approve">Approve</button>'
            '<button name="decision" value="reject">Reject</button>'
        )
        return page("Review a work sample", body + form(choice, token))

    def save(self, sent: Form) -> str:
        found = [one for one in self.archive.samples("draft") if one.id == sent.get("sample")]
        if not found or sent.get("decision") not in ("approve", "reject"):
            return "That sample is no longer waiting, or no button was chosen."
        approve, note = sent["decision"] == "approve", sent.get("note", "").strip()
        if not approve and not note:
            return "Say what is wrong, so that the next draft can be better."
        self.archive.save(decide(found[0], approve, self.reviewer, note))
        return ""
