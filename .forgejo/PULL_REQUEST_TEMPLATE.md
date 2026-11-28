<!-- Lines like this one are hidden when the description is rendered. Fill in each section below and delete any that does not apply. -->

<!-- Open this pull request against `staging`. Only release pull requests target `main`. -->

## Summary

<!-- Briefly describe what changed and why. Write "Closes #<Issue Number>" if the change resolves an issue. -->

## Changes

<!-- List each change on its own line. -->

-

## Testing

<!-- Describe how you verified the change. Include the query and response, before-and-after measurements, or steps a reviewer can follow to reproduce the result. If the unit tests are sufficient, say so. -->

## AI use

<!-- Select the level of AI assistance used. Review and verify all submitted changes regardless of the selection. -->

- [ ] None
- [ ] Minor: autocomplete or suggestions for a few lines
- [ ] Some: AI drafted parts of the change, the rest was written by hand
- [ ] Most: AI wrote the bulk of the change, edited by hand
- [ ] All: AI wrote the whole change, reviewed and tested by hand

## Checklist

<!-- Tick each item before requesting review, and delete any that do not apply. Tests, formatting, linting, type checks, and secret scanning are not listed because CI runs them. -->

- [ ] Selected `staging` as the target branch
- [ ] Tested the changes locally and documented the testing steps
- [ ] Added unit tests for new functionality and regression tests for bug fixes, as applicable
- [ ] Reviewed the entire diff for unintended changes, secrets, and `.env` values
- [ ] Followed Conventional Commits in the title and every commit subject
- [ ] Ran `uv run pytest evals` if prompts or tool selection changed
- [ ] Updated the README and `.env.example` if any variables, routes, or commands changed
