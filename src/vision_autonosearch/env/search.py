"""A tool environment assembled from pluggable parts.

    SearchEnvironment(text=MyTextIndex(), visual=MyImageIndex(), documents=MyDocumentStore(),
                      reader=LLMGoalReader(chat_model))

The session keeps the episode-local source handles, renders observations in the layout the released models
saw during training, and runs `visit` as fetch-then-read. The backends only answer queries.

The paper's offline corpus follows the SearchEyes search world (text and image retrieval over an
entity-centric knowledge corpus). Any index with the interfaces below can stand in for it.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import json

from .base import EnvironmentFailure, ToolEnvironment, ToolResult, ToolSession

MAX_SEARCH_CHARS = 24000
MAX_GOAL_CHARS = 2000


@dataclass
class SearchHit:
    title: str
    url: str               # what `visit` will be asked to read; offline documents may use offline://...
    snippet: str = ''
    source: str = ''       # site or publisher name


@dataclass
class Document:
    text: str
    title: str = ''
    source_status: str = 'body_available'   # body_available | summary_only | content_unavailable


class TextSearchBackend(ABC):
    @abstractmethod
    def search(self, query: str, k: int) -> list:
        """Ranked SearchHit list. Raise EnvironmentFailure if the index itself fails."""


class VisualSearchBackend(ABC):
    @abstractmethod
    def search(self, image_path: str, region: list, k: int) -> list:
        """Ranked SearchHit list for the region [x1, y1, x2, y2] (0-1) of the image."""


class DocumentStore(ABC):
    @abstractmethod
    def fetch(self, url: str):
        """Document for a URL returned by search, or None when it cannot be read."""


class GoalReader(ABC):
    @abstractmethod
    def read(self, text: str, goal: str) -> dict:
        """{'summary', 'evidence' (verbatim excerpts of `text`), 'limitations', 'coverage'} for the goal.
        Raise EnvironmentFailure when the reader model fails."""


class SearchSession(ToolSession):
    def __init__(self, env, image):
        self.env, self.image = env, image
        self.handles, self.hits = {}, {}      # url -> R#, R# -> SearchHit

    def _handle(self, hit):
        if hit.url not in self.handles:
            ref = f'R{len(self.handles) + 1}'
            self.handles[hit.url], self.hits[ref] = ref, hit
        return self.handles[hit.url]

    def _search_result(self, kind, hits, render):
        if not hits:
            return ToolResult(f'[{kind} Search Results]\nNo results.', True)
        refs = [self._handle(h) for h in hits]
        lines = [render(i, h, ref) for i, (h, ref) in enumerate(zip(hits, refs), 1)]
        urls = '\n'.join(f'{ref} visit_url: {h.url}' for h, ref in zip(hits, refs))
        text = f'[{kind} Search Results]\n' + '\n'.join(lines) + '\n\nVisit URLs (copy exactly):\n' + urls
        if len(text) > MAX_SEARCH_CHARS:
            return ToolResult(f'Search observation exceeds {MAX_SEARCH_CHARS} characters; narrow the query.', False)
        return ToolResult(text, True, tuple(dict.fromkeys(refs)))

    def text_search(self, query):
        if not isinstance(query, str) or not query.strip():
            return ToolResult('Invalid text_search: provide a nonempty query.', False)
        hits = self.env.text.search(query, self.env.k)
        return self._search_result('Text', hits, lambda i, h, ref:
                                   f'[Passage {i}]\nTitle: {h.title}\nref_id: {ref}\nSummary:\n{h.snippet}\n')

    def visual_search(self, image, region):
        if image != 'img_1':
            return ToolResult("Invalid visual_search: use image='img_1'.", False)
        hits = self.env.visual.search(self.image, list(region), self.env.k)
        return self._search_result('Visual', hits, lambda i, h, ref:
                                   f'{i}. title: {h.title}\n   source: {h.source}\nref_id: {ref}')

    def visit(self, url, goal):
        ref = self.handles.get(url)
        if ref is None or not isinstance(goal, str) or not 1 <= len(goal.strip()) <= MAX_GOAL_CHARS:
            return ToolResult('Invalid visit: copy a returned visit_url and provide a nonempty goal '
                              f'(<={MAX_GOAL_CHARS} characters).', False)
        document = self.env.documents.fetch(url)
        if document is None or not document.text.strip():
            return ToolResult('Visit unavailable: content_unavailable. Try another source or goal; '
                              'do not assume it was read.', False, (ref,))
        result = self.env.reader.read(document.text, goal)
        if any(quote not in document.text for quote in result.get('evidence', [])):
            raise EnvironmentFailure('reader returned evidence that is not verbatim source text')
        result = dict(result, url=url, ref_id=ref, source_status=document.source_status)
        return ToolResult(json.dumps(result, ensure_ascii=False), True, (ref,))


class SearchEnvironment(ToolEnvironment):
    def __init__(self, text, visual, documents, reader, k=10):
        self.text, self.visual, self.documents, self.reader, self.k = text, visual, documents, reader, k

    def open(self, image, work_dir):
        return SearchSession(self, image)
