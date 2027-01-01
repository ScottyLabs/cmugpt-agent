# Contributing

Thanks for your interest in contributing to Bark. This repository contains the Agent, the Python service behind the Bark web app. The web app is maintained in the [Surface repository](https://git.cmu.dev/ScottyLabs/cmugpt-surface). See the [README](README.md) for setup and architecture.

## Contribution workflow

1. For anything larger than a bug fix, start with an issue. Pick an existing one from the tracker or open a new one.
1. Set up a local environment by following the README.
1. Create a branch from `staging`, make your change with tests, and update any affected documentation.
1. Keep each commit focused on one change and follow Conventional Commits.
1. Open a pull request against `staging`, fill in the template, and wait for CI and the preview deployment.
1. A maintainer then releases `staging` to `main`, which deploys the change to production.

## What to contribute

You can open a pull request directly for bug fixes, unit tests for untested behavior, documentation fixes, and small refactors that do not change behavior. Bug fixes should include a regression test.

Discuss larger changes in an issue before starting implementation. Check the [issue tracker](https://git.cmu.dev/ScottyLabs/cmugpt-agent/issues) first, because an issue may already exist. Larger changes include new tools or tool groups, changes to tool selection, prompt changes that alter answers, new dependencies, and any change to authentication, secrets, or deployment.

Contributions must not include:

- generated code that the author has not read and verified (see [AI assistance](#ai-assistance)),
- reformatting of files that the change does not otherwise touch, or
- new dependencies for functionality the standard library already provides.

## Questions, bugs, and security

Ask questions in Slack.

Report bugs in the [issue tracker](https://git.cmu.dev/ScottyLabs/cmugpt-agent/issues). Include the query you sent, the model, the actual and expected responses, and whether the problem occurred on bark.scottylabs.org or in a local build. For a local build, include the agent's log output for the request, which shows which tools ran.

Report security vulnerabilities to a maintainer in Slack instead of opening a public issue, so they can be fixed before the details become public.

## Setting up

Follow the [Installation](README.md#installation) section of the README. The recommended setup is the Nix dev shell, which provides PostgreSQL, loads the shared development secrets, and installs the same Git hooks used in CI. With a manual installation, run the [checks](#checks) yourself before pushing.

The service listens on port 5055. To test your changes through the web app, run the Surface locally with `AGENT_API_URL` set to `http://127.0.0.1:5055`. Both services must use the same `AGENT_SHARED_SECRET`. With a manual installation, the secret can be left empty on both sides if `AGENT_ALLOW_UNAUTHENTICATED=1` is set in the agent's `.env`. In production, the service does not start with an empty secret or with unauthenticated access enabled.

## Making your change

Create a branch from `staging`, and keep each branch focused on one change.

### Branches

The repository has two long-lived branches, `staging` and `main`. All pull requests are merged into `staging`, which Kennel deploys to the staging environment so that changes can be tested together before a release. `main` reflects what is running in production and is updated only when a maintainer releases `staging` (see [Releases](#releases)). As a result, `staging` always contains every commit on `main`.

Name working branches after the type of change and the issue they address:

```
<type>/<issue>-<short-name>
```

- `type` is the Conventional Commits type of the change, such as `fix` or `docs`.
- `issue` is the issue number. Omit it if there is no issue.
- `short-name` is a brief, hyphenated description in lower case.

For example, `perf/24-stream-scrubber` is a performance improvement for issue 24, and `docs/branching-and-releases` is a documentation change with no associated issue. Branches created by the dependency bot use the `renovate/` prefix.

### Tests

Run the unit tests before every push. They run offline:

```sh
DATABASE_URL="" uv run pytest
```

An empty `DATABASE_URL` selects the in-memory store, so the tests do not need a running PostgreSQL instance.

Add unit tests for changes in behavior. Bug fixes should include a regression test that reproduces the bug.

Live evaluations take longer to run. They call OpenRouter and the MCP server, and the requests are billed to the configured API keys. Run them when you change the prompts, the tools, or the default model:

```sh
uv run pytest evals
```

They require `OPENROUTER_API_KEY` and `MCP_SERVER_URL` and are skipped if either is unset.

### Checks

The Nix dev shell installs the same Git hooks used in CI. They run on every commit, and `prek run --all-files` runs them against the whole repository. See Kennel's [local development guide](https://docs.kennel.scottylabs.org/guides/local-development/#git-hooks) for details.

Without Nix, run the Python checks locally and let CI run the rest:

```sh
uv run ruff check
uv run ruff format
uv run ty check
```

CI reports the location of formatting and punctuation violations. Fix them and push again.

### Documentation

If you add or rename an environment variable, route, or command, update the README section that documents it in the same pull request.

### Dependencies

Add dependencies with uv so the lockfile stays in sync, and commit `pyproject.toml` and `uv.lock` together. Production builds use the lockfile and fail if it is out of date.

```sh
uv add <package>                # runtime
uv add --group dev <package>    # development only
```

## Code style

Tools enforce most of these rules. The rest are checked in review.

### Tooling

ruff enforces pycodestyle (layout), Pyflakes (unused and undefined names), pyupgrade (outdated syntax), bugbear (likely bugs), simplify (needlessly complex constructs), isort (import order), pep8-naming (see [Naming](#naming)), and the pydocstyle checks on docstring form (see [Docstrings](#docstrings)). `ruff format` determines layout and wraps code at 88 characters, and `ruff check` applies fixes automatically.

The line-length rule (E501) is the only rule disabled for the whole project. Kennel's shared formatter joins a comment line to the next when a sentence wraps across them, so a long sentence ends up on one line. See [Comments](#comments) for how to write within that limit. No other rule should be disabled for the whole project.

If a single line needs an exception, name the rule in the directive and give a reason, either after the directive or in a comment above it. Remove directives that are no longer needed.

### Syntax and types

The project targets Python 3.12 and uses its syntax, such as `int | None` instead of `Optional[int]` and built-in generics such as `list[str]` instead of the `typing` forms.

Annotate every function signature, including parameters and the return type. ty checks the annotations in CI and treats warnings as errors. Use `Any` only where the shape of a value is unknown, such as a request body before validation.

### Naming

Names follow [PEP 8](https://peps.python.org/pep-0008/#naming-conventions), and ruff's pep8-naming rules enforce the conventions. Modules and packages have short, lowercase names. Functions, methods, variables, and arguments use `snake_case`. Classes use `CapWords`, and exception classes end in `Error`. Module constants use `UPPER_CASE`. Prefix a helper that is an implementation detail of its module with an underscore, so that a module's unprefixed names form its public interface.

### Docstrings

Docstrings follow [PEP 257](https://peps.python.org/pep-0257/). ruff enforces the parts it can check: the summary fits on one line and ends with a period, a blank line separates it from any further text, and the closing quotes of a multi-line docstring are on their own line.

A docstring describes what a module, class, or function does and how to use it. Start function docstrings with a short imperative summary, such as "Return whether the turn requires MCP tools.", and keep the imperative mood in the sentences that follow. Document any parameters, return values, side effects, or exceptions that require additional explanation. Implementation details belong in comments, and history belongs in commit messages.

Every module starts with a docstring that states what the module is responsible for. One sentence is enough for a simple module. Larger modules can also describe how they relate to the rest of the service.

### Comments

Comments follow [PEP 8](https://peps.python.org/pep-0008/#comments). Write complete sentences, and place a block comment directly above the code it describes, at the same indentation. Use inline comments sparingly.

Use comments to help readers understand complex or non-obvious code:

- Introduce a meaningful group of statements with a short comment that says what the block does.
- Explain non-obvious behavior, algorithms, assumptions, and constraints.
- Include the rationale when it provides important technical context, such as a security, concurrency, or protocol constraint.
- Give the meaning or unit of a constant when its name does not make it clear.

Write direct, natural English. Avoid chaining several ideas into one sentence, and avoid fragments that drop the words a sentence needs. When a comment contains several ideas, use short, independent sentences. Describe the current behavior rather than how the code used to work, and do not repeat what the code already says. Keep comments accurate when the code changes.

Keep comment lines within about 88 characters so they are easy to scan. Because the formatter joins a sentence that wraps across lines, put each sentence on its own line instead of wrapping it.

### Configuration and logging

Read configuration through `get_settings()` from `cmugpt.settings` rather than accessing `os.environ` directly. Call it inside the function that needs the value, not at import time. Each call reads the current environment, so tests can override individual variables and credentials can be rotated without restarting the service.

Log through a module logger, `logger = logging.getLogger(__name__)`, and never with `print`. Use the warning level when the code falls back to a degraded path, and the info level for events worth seeing in production. Never log API keys, the shared secret, or the text of user messages.

## Commit messages

Commit subjects follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<scope>): <description>
```

- `type` is one of `feat`, `fix`, `refactor`, `docs`, `test`, `build`, `ci`, `chore`, or `perf`.
- `scope` is optional and names the area: `api`, `graph`, `memory`, `maps`, `evals`, or `deploy`.
- `description` is in the imperative mood and lower case, with no trailing period. Keep the whole subject within 72 characters.

### One change per commit

Keep each commit focused on one logical change. For example, put a refactor that prepares for a behavior change in its own commit. Most commits need only a subject line. Add a body when the diff alone does not explain why the change is needed.

### AI tools

Do not mention AI tools in commit messages. Co-author lines and generation trailers are not used, and the Git hook rejects co-author lines that name an AI tool. Record AI use in the pull request instead, as described below.

## AI assistance

You may use AI tools to write code. The pull request template asks how much of the change was written with AI, and your answer should reflect what actually happened. Review and verify all code you submit, including code written with AI assistance.

Editor and agent state directories (`.cursor`, `.aider*`, `.continue`, `.copilot`) are listed in `.gitignore`. Do not force-add them.

## Opening a pull request

### Before opening

- Rebase the branch onto `staging` and squash any fixup commits, so that each commit stands on its own.
- Target `staging`. Forgejo selects `main` by default, so check the target branch before opening the pull request. Only release pull requests target `main`.
- Write the title in the form of a commit subject. If the pull request is squashed, the title becomes the commit subject.
- Fill in the template. If the change resolves an issue, write `Closes #<Issue Number>` in the description so that Forgejo closes the issue when the pull request is merged.

### After opening

CI runs the hooks and the unit tests, and Kennel deploys the branch as a [preview](https://docs.kennel.scottylabs.org/guides/previews/). If a check fails, the CI log shows the failing line. Push a fix to run the checks again.

### Testing in the web app

Kennel's comment on the pull request links to your preview's agent. Opening that link switches Surface staging to your agent, so you can test the change in the web app:

1. Sign in at <https://cmugpt-surface-web-staging.scottylabs.net>.
1. Open the agent link from Kennel's comment in the same browser. It redirects to Surface staging, which shows a banner with the pull request number and commit. If Surface reports that the preview is not running, wait for the deployment to finish and open the link again.
1. Send messages as usual. To switch back to the staging agent, click "Use the staging agent" in the banner.

The selection applies only to your browser and expires after 12 hours. Chats are stored by Surface staging, so the staging agent and your preview share them. Memory is stored by each agent, and your preview starts with an empty memory. Kennel removes the preview when the pull request is merged or closed, and the link then stops working.

### Review

Another team member reviews each pull request. Reviewers check that the change matches its summary, that the logic is sound, and that the code is clear. They also check test coverage, documentation, and whether the diff contains sensitive information. If your pull request has not been reviewed within a week, ask in Slack.

Address review comments in new commits while the review is open. Once the pull request is approved, squash those commits into the ones they amend and force-push.

The reviewer then merges the pull request. Fast-forward is the default merge method and preserves the commits as written. If the branch still contains merge commits or fixup commits, the reviewer squashes it into a single commit that takes its subject from the title. Merge commits are disabled for this repository.

## Releases

A release fast-forwards `main` to `staging`, and Kennel then deploys `main` to production. Releases are handled by maintainers.

### When to release

Release at least once a week whenever `staging` is ahead of `main`. CI fixes, security updates, and fixes for production issues should be released the same day they are merged. Frequent releases keep the two branches from drifting apart, so a branch created from `staging` closely matches what is in production.

### Steps

1. Confirm that CI passes on the latest `staging` commit.
1. Check that the staging deployment is healthy. `https://cmugpt-agent-agent-staging.scottylabs.net/api/health` should return HTTP 200 with `"status": "ok"`.
1. Send a test query to the staging deployment, through the web app if possible, and verify that the response streams to completion.
1. If the release changes `ALLOWED_MODELS`, check that it still matches `AGENT_MODELS` in Surface. The agent rejects unlisted models with HTTP 400.
1. Open a release pull request from `staging` to `main` titled `chore: release <YYYY-MM-DD>`, and list the included pull requests in the description.
1. Merge it using fast-forward. Squashing would create a commit on `main` that is not on `staging`, which would prevent future releases from fast-forwarding.
1. Tag the new head of `main` as `v<YYYY.MM.DD>` and publish a Forgejo release, using the list of pull requests as the release notes. If there is more than one release in a day, append a number, as in `v2026.11.28.1`.
1. Verify that production is healthy. `https://api.cmugpt-agent.scottylabs.org/api/health` should return HTTP 200.

### Urgent fixes

Urgent fixes follow the same process, because nothing is merged directly into `main`. Open the pull request against `staging` and release as soon as it is merged. If `staging` contains a change that is not ready for production, revert it before the release and reapply it afterwards.

### Rolling back

To roll back a release, revert the offending commits in a pull request against `staging` and release again. Do not reset or force-push `main`, because the next release would reintroduce the same commits.
