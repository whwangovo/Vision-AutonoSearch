"""The composable search environment, the goal reader and the HTTP service, with in-memory backends."""
from http.server import ThreadingHTTPServer
import json
import threading
import unittest

from vision_autonosearch.env.base import EnvironmentFailure
from vision_autonosearch.env.http import HTTPToolEnvironment, make_handler
from vision_autonosearch.env.reader import LLMGoalReader
from vision_autonosearch.env.search import (Document, DocumentStore, SearchEnvironment, SearchHit,
                                            TextSearchBackend, VisualSearchBackend)
from vision_autonosearch.llm.base import ChatModel, ChatResult

PAGE = 'The bridge opened in 1932. ' * 40


class Text(TextSearchBackend):
    def search(self, query, k):
        if query == 'down':
            raise EnvironmentFailure('index down')
        return [SearchHit('Bridge history', 'https://a.example/bridge', 'Opened in 1932.'),
                SearchHit('Other', 'https://b.example/other', 'Unrelated.')][:k]


class Visual(VisualSearchBackend):
    def search(self, image_path, region, k):
        return [SearchHit('Bridge photo', 'https://a.example/bridge', source='Example')]


class Store(DocumentStore):
    def fetch(self, url):
        return Document(PAGE, 'Bridge history') if url == 'https://a.example/bridge' else None


class Model(ChatModel):
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def chat(self, messages, *, tools=None, json_mode=False, **sampling):
        self.calls.append(json.loads(messages[1]['content'].split('\nReturn all THREE')[0]))
        return ChatResult({'role': 'assistant', 'content': json.dumps(self.reply)}, 'stop')


def environment(reply=None):
    reply = reply or {'summary': 'Opened in 1932.', 'evidence': [0], 'limitations': ''}
    return SearchEnvironment(Text(), Visual(), Store(), LLMGoalReader(Model(reply)))


class Search(unittest.TestCase):
    def test_handles_are_stable_across_tools(self):
        session = environment().open('/x.png', '/tmp')
        visual = session.execute({'tool': 'visual_search', 'arguments': {'image': 'img_1', 'region': [0, 0, 1, 1]}})
        text = session.execute({'tool': 'text_search', 'arguments': {'query': 'bridge'}})
        self.assertEqual((visual.source_refs, text.source_refs), (('R1',), ('R1', 'R2')))
        self.assertIn('R2 visit_url: https://b.example/other', text.observation)
        self.assertTrue(text.observation.startswith('[Text Search Results]\n[Passage 1]\nTitle: Bridge history'))

    def test_visit(self):
        session = environment().open('/x.png', '/tmp')
        session.text_search('bridge')
        result = session.visit('https://a.example/bridge', 'When did it open?')
        body = json.loads(result.observation)
        self.assertEqual((result.valid, result.source_refs, body['ref_id']), (True, ('R1',), 'R1'))
        self.assertIn(body['evidence'][0], PAGE)
        self.assertFalse(session.visit('https://never.returned/', 'x').valid)
        self.assertFalse(session.visit('https://b.example/other', 'x').valid)  # unreadable: ordinary outcome

    def test_backend_failure(self):
        session = environment().open('/x.png', '/tmp')
        with self.assertRaises(EnvironmentFailure):
            session.text_search('down')

    def test_reader_schema_failure(self):
        session = environment({'summary': 'x', 'evidence': [999], 'limitations': ''}).open('/x.png', '/tmp')
        session.text_search('bridge')
        with self.assertRaises(EnvironmentFailure):
            session.visit('https://a.example/bridge', 'goal')

    def test_reader_chunks_long_documents(self):
        model = Model({'summary': 's', 'evidence': [0], 'limitations': ''})
        result = LLMGoalReader(model).read('x' * 100_000, 'goal')
        self.assertEqual((result['coverage']['chunks'], len(model.calls)), (3, 4))  # 3 maps + 1 reduce
        self.assertIn('document', model.calls[-1])


class HTTP(unittest.TestCase):
    def test_round_trip(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(environment()))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = HTTPToolEnvironment(f'http://127.0.0.1:{server.server_port}')
            session = client.open('/x.png', '/tmp')
            result = session.text_search('bridge')
            self.assertEqual(result.source_refs, ('R1', 'R2'))
            with self.assertRaises(EnvironmentFailure):
                session.text_search('down')
            session.close()
        finally:
            server.shutdown()


if __name__ == '__main__':
    unittest.main()
