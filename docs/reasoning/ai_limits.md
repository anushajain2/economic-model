# Where AI can't simply take over

**Parameters:** `limits.face_to_face` · `limits.licence` · `limits.mistakes`

Trials measure how much time AI saves on a piece of work done at a desk. Four things can stand between that and the same saving in a real job.

| Limit | Rule | Central | Range |
| --- | --- | --- | --- |
| Hands or presence | Software saves no time | none | none |
| Face to face | Saving falls by this share x how much the job deals with people in person | 0.8 | 0.6 to 1 |
| Licensed sign-off | Saving falls by this share x the part of the job's workers who say their job requires a licence from a government | 0.3 | 0.15 to 0.5 |
| Costly mistakes | Saving falls by this share x how serious mistakes are | 0.25 | 0.1 to 0.4 |

## Reasoning

1. **Hands or presence.** Today's software can't lift, repair, drive or care for someone. Robots are outside this version of Ripple. The list of activities is in `trials/limits.yaml`.
2. **Face to face.** When a customer is in the room, the conversation itself is the service. AI can prepare for it and write it up, which is perhaps a fifth of the time. So in a job that always deals with people in person, 80% of the saving is lost.
3. **Licensed sign-off.** The law makes one person answer for the result, so they must read all of it, however good it looks. Reading and checking carefully takes roughly a third of the time that doing the work takes.
4. **Costly mistakes.** Where an error can hurt someone or is hard to undo, people check more than the trial's graders would. We take a quarter of the saving as the cost of that extra check in the most serious jobs.

How strongly a limit applies comes from workers' own ratings in O\*NET, from 1 (never, or not serious) to 5. A rating of 1 means the limit doesn't apply and 5 means it applies in full. For face-to-face work we average the two ratings. For mistakes we take the highest of the three, because one serious risk is enough.

When several limits apply, each takes its share of what the others leave.

## Limits of this reasoning

These shares are judgements. They matter most for teaching, sales and health jobs. Sensitivity runs show how much.
