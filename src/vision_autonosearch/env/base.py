"""The tool environment behind text_search, visual_search and visit.

Implement `ToolEnvironment.open` and the three tool methods of `ToolSession` to plug in any search stack.
`env.search.SearchEnvironment` assembles a session from pluggable search backends, a document store and
a goal reader; `env.http` runs any environment as a service and connects to it.

Contract every implementation keeps, because the reward depends on it:
- A session belongs to one rollout and one image (`img_1`).
- Search observations give each source an episode-local handle (`R1`, `R2`, ...) and list the handles in
  `ToolResult.source_refs`. The same source keeps its handle for the whole episode. The policy cites these
  handles as `[R1]`, and the reward credits an external fact only when it sits behind a handle the answer
  cites.
- `visit` returns JSON with a generated `summary`, verbatim `evidence` excerpts copied from the source,
  `limitations`, `coverage` and `source_status`; its `source_refs` is the handle of the visited source.
  Excerpts must be verbatim: the reward checks judge snippets against observation text.
- An invalid request (bad arguments, a URL never returned by search, an unreadable page) is an ordinary
  observation with `valid=False`.
- A backend failure (a dead index, a failed summarizer call) raises `EnvironmentFailure`. The episode is
  then left unscored, never scored as the policy's mistake.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

TOOL_NAMES = ('text_search', 'visual_search', 'visit')


class EnvironmentFailure(RuntimeError):
    """The environment failed; the episode cannot be scored."""


@dataclass
class ToolResult:
    observation: str
    valid: bool
    source_refs: tuple = ()
    metadata: dict = field(default_factory=dict)


class ToolSession(ABC):
    @abstractmethod
    def text_search(self, query: str) -> ToolResult:
        ...

    @abstractmethod
    def visual_search(self, image: str, region: list) -> ToolResult:
        """`region` is [x1, y1, x2, y2] normalized to 0-1 on the session image."""

    @abstractmethod
    def visit(self, url: str, goal: str) -> ToolResult:
        ...

    def close(self):
        pass

    def execute(self, action):
        """Run one canonical action {'tool', 'arguments'} (harness.actions.canonical_action)."""
        name, arguments = action['tool'], action['arguments']
        if name not in TOOL_NAMES:
            return ToolResult(f'Unknown tool {name!r}. Available tools: {", ".join(TOOL_NAMES)}.', False)
        return getattr(self, name)(**arguments)


class ToolEnvironment(ABC):
    @abstractmethod
    def open(self, image: str, work_dir: str) -> ToolSession:
        """A fresh session for one rollout on `image`; `work_dir` may hold caches and logs."""
