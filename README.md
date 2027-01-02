# Bark Agent

Bark Agent is the backend for Bark, ScottyLabs' campus assistant for Carnegie Mellon University. It processes chat requests, retrieves campus information through MCP tools, and streams responses back to the web application.

The agent uses LangGraph to coordinate model calls, tool execution, and memory retrieval. It also handles request validation, moderation, and output checks.

## Overview

Bark has two services:

- The Surface ([cmugpt-surface](https://git.cmu.dev/ScottyLabs/cmugpt-surface)) is the web application and its server. It authenticates users, stores chats, and forwards each message to the Agent.
- The Agent (this repository) answers each message. It runs a LangGraph agent that calls models through OpenRouter and uses the campus tools the question needs. The checked answer is streamed back to the Surface.

Campus data comes from the CMU MCP server ([mcp-server](https://git.cmu.dev/ScottyLabs/mcp-server)), which provides tools for maps, courses, dining, the student guide, and PRT buses over the Model Context Protocol. The Agent also maintains its own search index of the student guide, about 380 official CMU pages, and the linked pages it finds by crawling CMU websites. If the index does not answer a question, the model can read a CMU page directly. OpenAI provides embeddings for memory and page retrieval, as well as content moderation. PostgreSQL stores user memory, the page index, and daily model usage costs. Semantic search over user memory uses the pgvector extension.

```mermaid
flowchart TB
    browser["Browser"]
    surface["Surface<br/>web app and API server"]
    agent["Bark Agent<br/>(this repository)"]
    openrouter["OpenRouter<br/>language models"]
    mcp["CMU MCP server<br/>campus data tools"]
    openai["OpenAI<br/>embeddings, moderation"]
    postgres["PostgreSQL<br/>user memory, page index, usage"]
    pages["Student guide and<br/>official CMU pages"]

    browser -->|chat| surface
    surface -->|"POST /agent/respond/stream"| agent
    agent --> openrouter
    agent --> mcp
    agent --> openai
    agent --> postgres
    agent -->|"crawling, live page reads"| pages

    style agent stroke-width:3px
```

## Request lifecycle

Each request goes through the stages below. Some of them overlap: moderation runs alongside the first stages of the agent's work, and the answer is streamed while the model writes it.

1. Validation. The Surface sends the message, the chat history, and a hashed user identifier. The Agent validates the request size and checks the user's recorded model usage for the day. No model is called until these checks pass.
1. Input moderation. `turn.py` sends the message to OpenAI's moderation endpoint and starts the agent at the same time, which shortens the wait for the first text. The agent can prepare the request, retrieve context, and call the model before the check completes, but nothing is sent to the user and no tool runs until then. If the moderation request itself fails, the message is allowed.
1. Preparation. `planning.py` loads the campus tools, opens the memory store, and limits the length of the chat history. Every request includes all available tools except the groups the user has disabled, and the model decides which ones to call. All requests in a process share one MCP session, which `mcp_client.py` keeps open.
1. Retrieval. The LangGraph graph in `graph.py` first builds the request-specific context: the current date, the stored facts recalled for the user, and the passages and excerpts from CMU pages that best match the message.
1. Execution. The graph then alternates between model calls and tool calls until the model produces a final answer. If the retrieved content lacks the answer, the model can [read another CMU page](#linked-pages-and-live-retrieval). Campus tools requested together run in parallel, and the model must answer after six rounds of tool calls. Tool results are cached for a limited time that depends on how often the data changes. If a lookup fails, the agent can use a stale cached result and disclose its age. Tool output is marked as untrusted data, and the system prompt tells the model not to follow instructions in it.
1. Streaming and guards. The answer is streamed to the Surface as Server-Sent Events while the model writes it. `guards.py` checks the text before it is sent and stops the stream if the answer exposes a secret or copies a long passage of the system prompt.
1. Final response. The `maps/` package validates the requested map against the building catalog, and the complete answer is moderated. The `done` event then carries the final response. An answer that was stopped by a guard or flagged by moderation is replaced in this response, although some or all of its text may already have been streamed.
1. Background work. One task extracts facts about the user from the exchange, stores the new ones for later conversations, and corrects the ones that are out of date. For a sample of the answers that used campus data, `answer_check.py` asks a small model which claims the retrieved evidence does not support. It logs the number and type of those claims without their text. Neither task delays the response.

Memory contains only facts extracted from conversations and facts a user asks Bark to remember. Raw chat messages are not stored. Users can view and delete their facts through the Surface, and each user's memory is stored in a separate namespace.

## Project structure

```
cmugpt-agent/
│
├── src/cmugpt/
│   │
│   ├── api/                    # HTTP layer
│   │   ├── server.py           #   FastAPI app: lifespan, CORS, error responses, routers
│   │   ├── deps.py             #   Bearer token and body size checks shared by routes
│   │   └── routes/
│   │       ├── agent.py        #   /agent/respond, /agent/respond/stream, /agent/title
│   │       ├── memory.py       #   /memory/*
│   │       ├── health.py       #   /api/health
│   │       └── preview.py      #   / on pull request previews
│   │
│   ├── settings.py             # Environment variables
│   ├── schema.py               # Request and response models
│   ├── turn.py                 # Moderation, agent execution, and memory extraction for a turn
│   ├── planning.py             # Tools, memory, and history for each request
│   ├── graph.py                # LangGraph control flow
│   ├── prompts.py              # System prompt construction
│   ├── llm.py                  # OpenRouter chat clients and model usage costs
│   ├── mcp_client.py           # Shared MCP session and tool list
│   ├── mcp_tools.py            # Campus tools and group filtering
│   ├── tool_execution.py       # Parallel tool calls, time limits, and failures
│   ├── tool_cache.py           # Cached tool results
│   ├── guards.py               # Deterministic output checks
│   ├── answer_check.py         # Sampled verification of answers against retrieved evidence
│   ├── moderation.py           # OpenAI moderation for input and output
│   ├── openai_api.py           # Shared client for moderation and embeddings
│   ├── relay.py                # OpenAI relay for staging and preview deployments
│   ├── usage_limits.py         # Daily model usage limit per user
│   ├── title.py                # Chat title generation
│   ├── background.py           # Tasks that finish after the response
│   ├── outage_check.py         # Scheduled check of the production services
│   │
│   ├── knowledge/              # Searchable index of CMU pages
│   │   ├── pages.json          #   Official pages to index
│   │   ├── departments.json    #   Homepages of schools and departments
│   │   ├── offices.json        #   Homepages of student offices
│   │   ├── extract.py          #   Page and calendar text, split into passages
│   │   ├── index.py            #   Refresh, storage, and search
│   │   ├── keywords.py         #   BM25 keyword search
│   │   ├── links.py            #   Crawler for linked pages
│   │   ├── live.py             #   Page fetching and URL checks
│   │   └── tool.py             #   The guide_search_pages and guide_read_page tools
│   │
│   ├── memory/                 # Per-user long-term memory
│   │   ├── store.py            #   LangGraph store: PostgreSQL with pgvector, or in-memory
│   │   ├── facts.py            #   Recall, save, forget
│   │   ├── tools.py            #   The remember and forget tools available to the model
│   │   ├── extraction.py       #   Background fact extraction
│   │   └── manage.py           #   List, delete, clear
│   │
│   └── maps/                   # Campus map support
│       ├── buildings.py        #   Building catalog and aliases
│       ├── buildings.json      #   Catalog data
│       ├── tool.py             #   The maps_show_map tool
│       └── inference.py        #   Map validation and URL construction
│
├── tests/unit/                 # Offline unit tests, run by CI
├── evals/                      # Live evaluations, run manually
│
├── pyproject.toml              # Dependencies, entry point, tool configuration
├── flake.nix                   # Nix build, dev shell, and Kennel settings
├── secretspec.toml             # Secret declarations
└── .env.example                # Environment variable template
```

## Requirements

The recommended setup is the Nix dev shell, which requires:

- [Git](https://git-scm.com/downloads).
- Nix, installed with the ScottyLabs binary cache as described in Kennel's [local development guide](https://docs.kennel.scottylabs.org/guides/local-development/#installing-nix).
- Membership in the `slai` team, which grants access to the shared development secrets.

A [manual installation](#manual-installation) requires these tools and credentials instead:

- [Git](https://git-scm.com/downloads).
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.12 if needed.
- PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension.
- An [OpenRouter API key](https://openrouter.ai/settings/keys) and an [OpenAI API key](https://platform.openai.com/api-keys).

## Installation

Use the Nix dev shell for local development. It provides Python, uv, and PostgreSQL with pgvector, and it installs the same Git hooks used in CI. The shell also loads the team's shared development secrets from OpenBao, so no personal API keys or `.env` file are needed. [pitchfork](https://pitchfork.jdx.dev) then runs PostgreSQL and the service together.

1. [Join the `slai` team through governance](https://git.cmu.dev/ScottyLabs/governance#joining-a-team). Team membership grants access to the secrets.

1. Install Nix by following Kennel's [local development guide](https://docs.kennel.scottylabs.org/guides/local-development/#installing-nix).

1. Log in to OpenBao. This is needed once on each machine.

   ```sh
   nix run git+https://git.cmu.dev/ScottyLabs/kennel#login
   ```

1. Clone the repository and enter the dev shell.

   ```sh
   git clone ssh://forgejo@git.cmu.dev/ScottyLabs/cmugpt-agent.git
   cd cmugpt-agent
   nix develop
   ```

1. Start PostgreSQL and the service.

   ```sh
   pitchfork start --local
   ```

   pitchfork starts each process and waits until it is ready. The commands for daily use are listed under [Running the service](#running-the-service).

If secrets fail to load after you log in, check that your Andrew ID is listed in `data/teams/slai.yaml` in governance.

### Manual installation

Use a manual installation only if you cannot use the dev shell, for example without access to the team's secrets. These steps enable persistent memory, semantic search, and moderation. The service also runs without `OPENAI_API_KEY` or `DATABASE_URL`, with the limitations described under [Configuration](#configuration).

1. Clone the repository and install its dependencies.

   ```sh
   git clone https://git.cmu.dev/ScottyLabs/cmugpt-agent.git
   cd cmugpt-agent
   uv sync
   ```

1. Create the memory database. Install [PostgreSQL](https://www.postgresql.org/download/) and the [pgvector extension](https://github.com/pgvector/pgvector#installation), then create an empty database named `cmugpt_agent`. The service creates the extension, schema, and tables when it first starts.

1. Create the environment file and add your API keys.

   ```sh
   cp .env.example .env
   ```

   Then set the two keys in `.env`:

   ```
   OPENROUTER_API_KEY=<your OpenRouter key>
   OPENAI_API_KEY=<your OpenAI key>
   ```

   `MCP_SERVER_URL` and `DATABASE_URL` are already set. They point to the production MCP server and to the `cmugpt_agent` database on the default local socket.

1. Start the service.

   ```sh
   uv run cmugpt-agent
   ```

## Configuration

The service is configured through environment variables, which `settings.py` loads. `.env.example` lists each variable with its default.

| Variable | Purpose |
| -- | -- |
| `OPENROUTER_API_KEY` | OpenRouter key for chat, answer verification, memory extraction, and chat titles. Required to answer requests |
| `OPENAI_API_KEY` | OpenAI key for embeddings and moderation. If unset, moderation is skipped, the page index is not built, and users with more than 40 facts get their most recent facts instead of the most relevant ones. Without the index, guide questions use the MCP server. Staging and preview deployments store the relay token here instead |
| `OPENAI_BASE_URL` | Base URL for embedding and moderation requests. If unset, requests go directly to OpenAI. The `staging` and `preview` profiles set it to the production relay |
| `OPENAI_RELAY_TOKEN` | Token that staging and preview deployments use to authenticate with the relay. Only the `prod` profile sets it. If unset, the relay forwards no requests |
| `RELAY_REQUESTS_PER_MINUTE` | Requests the relay forwards per minute, across all clients. Default `60`. Deployments use the default, because `secretspec.toml` does not declare it |
| `DATABASE_URL` | PostgreSQL connection string. If unset, memory, the page index, and usage are stored in RAM and cleared when the service restarts |
| `MCP_SERVER_URL` | Base URL of the CMU MCP server, including the `/mcp` path. Required for campus data. If unset, the agent answers without campus tools |
| `AGENT_SHARED_SECRET` | Bearer token the Surface sends with every request. If unset, `/agent/*` and `/memory/*` return HTTP 503 |
| `AGENT_ALLOW_UNAUTHENTICATED` | Set to `1` to accept requests without `AGENT_SHARED_SECRET`. For local development only. The service does not start in production with this set |
| `ALLOWED_MODELS` | Comma-separated OpenRouter models a request may name. Other models are rejected with HTTP 400. Defaults to the models the Surface offers and those of its previous release. Keep it in sync with the Surface, and deploy the Agent before adding a model there |
| `AGENT_ENV` | Set to `production` to require `DATABASE_URL` and an `AGENT_SHARED_SECRET` of at least 32 characters at startup. The `prod`, `staging`, and `preview` profiles of `secretspec.toml` set it |
| `ALLOWED_ORIGINS` | Comma-separated browser origins allowed by CORS. Default `https://cmugpt.com` |
| `PORT` | Listening port. Default `5055` |
| `APP_URL` | Public URL of the deployment. Kennel sets it, and pull request previews use it to build their link to Surface staging |
| `COMMIT_HASH` | Commit of the deployed build. Kennel sets it, and `/api/health` reports it |
| `DEFAULT_MODEL` | Model for requests that do not name one. Default `openai/gpt-6-luna` |
| `FALLBACK_MODEL` | Model OpenRouter uses when the requested one is unavailable. Default `meta/muse-ember-1.1`. Set it to an empty value to disable the fallback |
| `CHAT_REASONING_EFFORT` | OpenRouter reasoning effort for chat answers. Default `low`. Higher levels delay the first visible text. If empty, each model uses its own default |
| `INDEX_PAGES` | Set to `0` to disable the page index. The `preview` profile disables it, so guide questions in previews use the MCP server |
| `DAILY_COST_LIMIT_USD` | Daily model usage limit per user, in USD. Default `0.05`. To change it in a deployment, set it in OpenBao |
| `ANSWER_CHECK_RATE` | Fraction of campus-data answers sampled for verification, from 0 to 1. Default `0.05`. Set it to `0` to disable verification. To change it in a deployment, set it in OpenBao |
| `ANSWER_CHECK_MODEL` | Model that verifies sampled answers. Default `meta/muse-ember-1.1`. Choose a different model from the one that writes the answers |
| `TITLE_MODEL` | Model for chat titles. Default `qwen/qwen3.7-flash` |
| `MEMORY_EXTRACTION_MODEL` | Model for background fact extraction. Default `qwen/qwen3.7-flash` |
| `CMU_MAPS_URL` | CMU Maps base URL, used to build map links. Default `https://cmumaps.com`. It must match `CMU_MAPS_ORIGIN` in the Surface, which rejects other origins |

Production does not use a `.env` file. Its `AGENT_SHARED_SECRET` is set so that only the Surface can call the service (see [Deployment](#deployment)).

## Running the service

### In the dev shell

`pitchfork` is available only inside the dev shell. In each new terminal, enter the shell before you run a `pitchfork` command:

```sh
cd cmugpt-agent
nix develop
pitchfork start --local
```

| Command | Purpose |
| -- | -- |
| `pitchfork start --local` | Start PostgreSQL and the service |
| `pitchfork list` | List the processes and their status |
| `pitchfork logs agent --tail` | Follow the service's output |
| `pitchfork stop --local` | Stop PostgreSQL and the service |

The processes keep running after you leave the shell.

### With a manual installation

```sh
uv run cmugpt-agent
```

### Health check

The service listens on port 5055. To check that it is running, call the health endpoint:

```sh
curl -s localhost:5055/api/health
```

```json
{"status":"ok","commit":null,"memory":{"backend":"postgres","initialized":true,"semantic_search":true,"embedding_model":"text-embedding-3-large","ready":true},"campus_tools":{"configured":true,"connected":true,"count":28},"campus_pages":{"ready":true,"passages":3026,"linked_pages":5593,"read_at":"2027-01-02T09:46:49.703403+00:00"}}
```

`commit` is the deployed commit, or `null` when `COMMIT_HASH` is unset, as in local development. `backend` is `in-memory` when `DATABASE_URL` is unset, and `semantic_search` is `false` when `OPENAI_API_KEY` is unset. `campus_tools` shows whether the MCP session is open and how many tools the server publishes. `campus_pages` shows the number of passages and linked pages in the index, and when the guide or the listed pages were last fetched. The first build takes about two minutes, or about five minutes through the relay. Linked pages are then added in stages over about half an hour. An MCP outage does not change the status, because the service still answers without campus data. If the memory store cannot be queried, the endpoint returns HTTP 503 with `"status": "degraded"`.

## API

Every route except `/` and `/api/health` requires an `Authorization: Bearer <secret>` header that matches `AGENT_SHARED_SECRET`. If no secret is configured, these routes return HTTP 503 unless `AGENT_ALLOW_UNAUTHENTICATED=1` is set for local development. Staging and preview deployments therefore need a secret as well.

| Route | Description |
| -- | -- |
| `POST /agent/respond` | Returns the complete response as JSON |
| `POST /agent/respond/stream` | Streams the response using Server-Sent Events |
| `POST /agent/title` | Generates a title for a chat from its first message |
| `GET /memory/{user_id}` | Lists a user's stored facts, with search and paging |
| `DELETE /memory/{user_id}/items/{kind}/{item_id}` | Deletes a stored fact |
| `DELETE /memory/{user_id}` | Deletes all of a user's stored facts |
| `GET /api/health` | Reports service status, the deployed commit, and the active memory backend |
| `GET /` | On a pull request preview, redirects to Surface staging with the preview's agent selected. Returns HTTP 404 on other deployments |

The dev shell exports the development secret as `AGENT_SHARED_SECRET`. To send a question from the dev shell:

```sh
curl -s localhost:5055/agent/respond \
  -H "Authorization: Bearer $AGENT_SHARED_SECRET" \
  -H 'content-type: application/json' \
  -d '{"query": "What is open for lunch near Gates?", "user_id": "example"}'
```

A manual installation that keeps `AGENT_ALLOW_UNAUTHENTICATED=1` from `.env.example` accepts the same request without the `Authorization` header.

Request fields for `/agent/respond` and `/agent/respond/stream`:

| Field | Description |
| -- | -- |
| `query` | The user's message. Required, up to 8,000 characters |
| `user_id` | Identifies the user for memory and the daily limit. The Surface sends a hash of the authenticated user |
| `message_history` | Earlier messages as `{"role", "content"}` objects. The most recent ones are used, up to 40 messages and 60,000 characters in total. Each message is cut off after 8,000 characters |
| `model` | OpenRouter model identifier. Must be in `ALLOWED_MODELS`. If omitted, `DEFAULT_MODEL` is used |
| `disabled_tools` | Tool groups the user has disabled: `maps`, `courses`, `eats`, `guide`, `bus` |

The streaming endpoint sends several types of events. `status` events report progress while tools run, and `delta` events carry the answer text as it is generated. A `map` event is sent when the answer includes a campus map, and a `memory` event when a fact is saved or removed. The stream ends with a `done` event that contains the complete response, or with an `error` event if the request fails.

The system prompt and tool definitions form a mostly stable prompt prefix. `graph.py` adds a cache marker after it, which OpenRouter translates for each provider. Keep request-specific context in the separate context message so the prefix remains eligible for caching. Cached input to the default model costs about a tenth of the regular input price, and the discount varies by model.

Before each request, the Agent compares the user's recorded model usage cost for the day with `DAILY_COST_LIMIT_USD`. Once the limit is reached, requests return HTTP 429 until midnight in Pittsburgh. Costs are recorded after each model call, so the request that crosses the limit still completes. They come from OpenRouter, or from an estimate when an answer is cancelled before its usage is reported. If the recorded usage cannot be read, requests are allowed. At $0.05, the limit allows an estimated 140 messages per day with the default model and 50 with the most expensive one the Surface offers.

## Campus pages

The Agent indexes the student guide and the official pages listed in `knowledge/pages.json`. To add a page, append an entry and restart the service:

```json
{"url": "https://www.cmu.edu/idplus/idcards/fees.html"}
```

| Field | Description |
| -- | -- |
| `url` | Page to index and to link in answers |
| `source` | Optional. URL to fetch instead of `url`, such as the calendar feed behind a calendar page |
| `max_passages` | Optional. Number of passages to keep from the start of a long page |

Choose pages that help students and do not require a login. Leave out news, staff directories, and pages for employees or alumni, because they compete with more useful pages in search results.

These pages refresh daily. A page that is temporarily unavailable is kept for up to 14 days.

### Linked pages and live retrieval

The Agent also crawls about 5,600 linked pages every week, including up to 80 from each website in `knowledge/departments.json` and `knowledge/offices.json`. To include another department or office, add its homepage to the corresponding file.

If the retrieved content does not answer a question, the model can read up to three additional CMU pages per request. Pages can contain hidden instructions, so only public HTTPS pages on `cmu.edu` are allowed, and their URLs must come from the index, the user's message, or a page read earlier in the request. Keep these restrictions when you change this code.

## Testing

```sh
DATABASE_URL="" uv run pytest    # offline unit tests
uv run pytest evals              # live evaluations
```

The unit tests in `tests/unit/` run offline with stubbed model responses. With an empty `DATABASE_URL`, they use an in-memory store and need neither API keys nor a running PostgreSQL instance.

The live evaluations in `evals/` send real questions to the configured model and MCP server. They cover tool use, prompt injection attempts, requests the agent should decline, and fabricated details. `test_tool_selection.py` checks which tools the model chooses for a set of campus and general questions, and it passes when at least 90% of the choices are correct.

The evaluations require `OPENROUTER_API_KEY` and `MCP_SERVER_URL` and are skipped when either is unset. Because they make external API requests, they may incur costs and are not part of the default `pytest` run. Run them when you change the prompts, the tools, or the default model.

## Development

The code is formatted and linted with ruff and type-checked with ty:

```sh
uv run ruff format    # format
uv run ruff check     # lint. The project configuration applies fixes.
uv run ty check       # type check
```

The dev shell installs Git hooks that run these checks and the unit tests on every commit. To run the hooks against the whole repository without committing:

```sh
prek run --all-files
```

## Deployment

[Kennel](https://docs.kennel.scottylabs.org/guides/deploying/) deploys the `agent` and `relay` services defined in `flake.nix`. `main`, `staging`, and every open pull request each get their own deployment of both services, which reads its secrets from the corresponding profile in `secretspec.toml`.

| Source | Environment | Profile | URL |
| -- | -- | -- | -- |
| `main` | Production | `prod` | <https://api.cmugpt-agent.scottylabs.org> |
| `staging` | Staging | `staging` | <https://cmugpt-agent-agent-staging.scottylabs.net> |
| Pull request | Preview | `preview` | `https://cmugpt-agent-agent-pr-<number>.scottylabs.net` |

Production is also available at its default Kennel URL, <https://cmugpt-agent-agent-main.scottylabs.net>. The `prod`, `staging`, and `preview` profiles set `AGENT_ENV=production`, so these deployments do not start without `DATABASE_URL` and an `AGENT_SHARED_SECRET` of at least 32 characters.

Each preview's root URL opens Surface staging with the preview's agent selected, so a pull request can be tested in the web app. [Testing in the web app](CONTRIBUTING.md#testing-in-the-web-app) describes the steps.

Changes reach production when a maintainer releases `staging` to `main`. The release process is described in the [Releases](CONTRIBUTING.md#releases) section of the contributor guide.

### Outage alerts

Every hour, a [scheduled workflow](.forgejo/workflows/outage-check.yml) checks the production agent and makes one real lookup for each campus service: dining, courses, course search, maps, bus, and guide. The workflow runs independently of the Agent, so it can also detect outages of the Agent itself.

A service that fails three attempts in a row is reported in an issue in this repository, titled `Bark outage: <services>`. Forgejo notifies everyone who watches the repository. The check comments on the issue when the list of affected services changes, and closes it once they have all recovered.

Forgejo runs scheduled workflows only from `main`. To run the same check locally without opening an issue, use:

```sh
uv run cmugpt-outage-check
```

### OpenAI relay

Only the production deployment stores the OpenAI API key. Staging and preview deployments send their embedding and moderation requests to the production relay at <https://cmugpt-agent-relay-main.scottylabs.net>, and they authenticate with the relay token stored as `OPENAI_API_KEY` in their profiles. The relay forwards each accepted request to OpenAI with the production API key.

The relay accepts only `text-embedding-3-large` and `omni-moderation-latest`. Across all clients, it forwards up to 60 requests and 640 KiB of embedding requests per minute, and it rejects embedding requests larger than 128 KiB. The relay instances in staging and previews do not forward requests, and `/api/health` on each relay reports whether it forwards.

To rotate the relay token, store the same new value as `OPENAI_RELAY_TOKEN` in `prod` and as `OPENAI_API_KEY` in `staging` and `preview`.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) describes the workflow, the branch and commit conventions, the code style, the pull request process, and the release process.

## Related repositories

- [cmugpt-surface](https://git.cmu.dev/ScottyLabs/cmugpt-surface): the web application and its server.
- [mcp-server](https://git.cmu.dev/ScottyLabs/mcp-server): the CMU MCP server that provides the campus data tools.
- [kennel](https://git.cmu.dev/ScottyLabs/kennel): the deployment platform.

## License

Apache License 2.0. See [LICENSE](LICENSE).
