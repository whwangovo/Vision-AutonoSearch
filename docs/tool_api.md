# Tool environment

The policy has three tools: `text_search`, `visual_search` and `visit`. Their schemas are in
`src/vision_autonosearch/assets/tools.json`. An environment implements `env.base.ToolEnvironment`, which
opens one `ToolSession` per rollout, bound to that rollout's image.

## Contract

| Tool | Arguments (canonical) | Observation |
|---|---|---|
| `text_search` | `query` | Ranked passages, each with a title, an `R#` handle and a snippet, then a `Visit URLs (copy exactly)` list mapping each handle to its `visit_url` |
| `visual_search` | `image` (always `img_1`), `region` `[x1, y1, x2, y2]` normalized to 0–1 | Ranked visually related pages, each with a title, a source and an `R#` handle, then the same URL list |
| `visit` | `url` (a returned `visit_url`), `goal` (≤ 2,000 characters) | JSON with `summary`, `evidence` (verbatim excerpts), `limitations`, `coverage`, `source_status`, `url`, `ref_id` |

The harness expands named regions (`full`, `center`, `top_half`, ...) and a bbox that arrives as a string
before calling the environment.

- **Handles.** `R1`, `R2`, ... are episode-local, and a source keeps its handle for the whole episode.
  `ToolResult.source_refs` lists the handles a call returned. The comparison judge reads each answer's
  citations against the observations behind those handles, so a handle the rollout never received earns
  nothing.
- **Verbatim evidence.** The comparison judge treats observation text as what the source says, so `visit`
  evidence must be copied from the source. `env.reader.LLMGoalReader` guarantees this: the model selects segment IDs and
  the program inserts the text.
- **`valid: false`** marks an ordinary outcome the policy must handle: bad arguments, a URL that was never
  returned, or an unreadable page. The rollout continues and is scored.
- **`EnvironmentFailure`** marks a backend failure: a dead index, or a failed reader call. The rollout is
  left unscored, and in RL its whole image group is dropped from the update.

`env.search.SearchEnvironment` implements the session side of this contract (handles, rendering, `visit`)
on top of four small interfaces: `TextSearchBackend`, `VisualSearchBackend`, `DocumentStore` and
`GoalReader`.

## HTTP service

RL rollouts run in many Ray workers, so the environment usually runs as its own service:

```bash
python -m vision_autonosearch.env.http --env mypkg.tools:build --port 18997
```

`mypkg.tools:build` is a zero-argument factory that returns a `ToolEnvironment`. Clients connect with
`env.http.HTTPToolEnvironment(url)`. The service must handle many sessions at once: up to 64 inputs × 8
rollouts are in flight during a batch.

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | | `{"status": "ready"}` |
| POST | `/open` | `{"image": "/abs/path.jpg", "work_dir": "/abs/dir"}` | `{"id": "<session>"}` |
| POST | `/execute` | `{"id": "<session>", "call": {"tool": "text_search", "arguments": {"query": "..."}}}` | `{"observation", "valid", "source_refs", "metadata"}`, or `{"environment_error": "..."}` |
| POST | `/close` | `{"id": "<session>"}` | `{"closed": true}` |

A non-2xx status means that the service itself failed. The client treats it as an environment failure.

## The environments used in the paper

- **Training: offline.** An offline search world built on the SearchEyes corpus, with dense and sparse text
  retrieval over entity documents, image retrieval over entity images, and `visit` summaries from
  DeepSeek-V4-Flash with thinking disabled. Offline documents use `offline://` URLs.
- **Evaluation: online.**
  - `text_search` uses Tavily and returns the top 10 results.
  - `visual_search` sends the image or a crop to Google Lens through Serper.
  - `visit` extracts the page text and reads it with the same goal reader.
  - Visit observations are capped at 12,000 characters, and other observations at 16,000.
  - Pages of the evaluated benchmarks are blocked.
