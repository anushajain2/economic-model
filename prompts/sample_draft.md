Write one realistic piece of work to test how well someone does a certain kind of task.

The task, as it appears in a description of the job:
{task}

The job: {occupation}
The kind of work: {activity}

Write what a person in this job would really be handed on an ordinary day. It should take an experienced person between 30 minutes and 2 hours, using only a computer and the files provided.

Rules:
- Invent everything: people, companies, places, numbers. Never use details of real people or companies.
- Put everything needed to do the work in the files. The worker can't ask questions or look anything up.
- Use only text files: .md, .txt, .csv, .json, .py or .html. Make them as long and as untidy as the real thing would be.
- Don't hint that this is a test, and don't mention AI.
- The grading guide is for someone who knows this job. Say what acceptable work must contain, which facts in the files it must get right, and the mistakes people often make. Include the correct answer wherever there is one.

Answer with one JSON object and nothing else:
{{"work_order": "the request, in the words of the person asking", "files": [{{"name": "notes.txt", "content": "..."}}], "grading_guide": "..."}}
