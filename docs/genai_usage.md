# Use of generative AI (required by the project FAQ)

The FAQ allows Gen AI if we state where and why. Edit this list so it matches what the
group actually did.

| Where | Tool | What for | How we checked it |
|---|---|---|---|
| Project design and first code draft | Claude (Anthropic) | Proposed the pipeline structure, the module skeletons and the dashboard layout from the project brief and our course notes | Ran every stage, read and changed the code, unit tests in `tests/`, compared results with sample images |
| Debugging | Claude | Explained error messages (pandas, scikit-learn, MLflow) | Fix confirmed by re-running |
| Video script wording | Claude | First draft of the narration | Rewritten in our own words and checked against our numbers |
| Not used for | - | Labelling the validation images, writing the insights, choosing which results to report | Done by the group |

Why: to spend our time on data quality, validation and interpretation rather than
boilerplate. Every number in the video and the dashboard comes from our code running on the
real data.
