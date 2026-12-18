import json
import unittest

from vision_autonosearch.reward import evidence as e

VISIT = json.dumps({'summary': '', 'evidence': [
    'A pop-up boutique of about 25 spray-art canvases appeared on Fifth Avenue near Central Park on 12 October.\n'
    'Tourists were able to buy Banksy art for just $60 each. The artist wrote: "Please note this was a one-off."']})
OBS = [{'id': 'O0', 'tool': 'text_search', 'text': 'Banksy is a pseudonymous England-based street artist.',
        'source_refs': ['R1', 'R2']},
       {'id': 'O1', 'tool': 'visit', 'text': VISIT, 'source_refs': ['R10']}]
ITEM = {'id': 'vai_1', 'task': 'vai', 'image': 'img.png',
        'requirements': [{'id': 'C1', 'text': 'Banksy sold signed originals at a New York stall.'},
                         {'id': 'C2', 'text': 'Explains the contrast between the $60 price and the artist.'}],
        'penalties': [{'id': 'B1', 'text': 'Calls the seller Banksy himself.'}],
        'reference': 'A pop-up stall near Central Park sold genuine Banksy canvases for $60 each.'}
GOOD = ('The stall sold Banksy originals for $60.\n'
        'A biography source records that "Tourists were able to buy Banksy art for just $60 each" [R10].')


class RolloutChecks(unittest.TestCase):
    def test_real_quote_passes(self):
        self.assertEqual(e.fabricated_quotes(GOOD, OBS), [])

    def test_invented_quote_caught(self):
        bad = GOOD + '\nThe BBC report adds that "Banksy himself sat at the stall and signed every canvas".'
        self.assertEqual(len(e.fabricated_quotes(bad, OBS)), 1)

    def test_same_answer_without_the_source_is_caught(self):
        self.assertEqual(len(e.fabricated_quotes(GOOD, OBS[:1])), 1)

    def test_visible_text_quote_not_checked(self):
        self.assertEqual(e.fabricated_quotes('A placard reads "This is not a photo opportunity".', []), [])

    def test_image_text_quoted_again_later_not_checked(self):
        ans = ('The subtitle reads "The best I can give you is a fake smile and dead eyes." I could not find the '
               'source of the "The best I can give you is a fake smile and dead eyes." line.')
        self.assertEqual(e.fabricated_quotes(ans, OBS), [])

    def test_short_quotes_do_not_shift_pairing(self):
        ans = ('Signs say "$60" and "SPRAY ART". A biography source records that '
               '"Tourists were able to buy Banksy art for just $60 each" [R10].')
        self.assertEqual(e.attributed_quotes(ans), ['Tourists were able to buy Banksy art for just $60 each'])

    def test_ellipsis_fragments_checked_separately(self):
        ans = ('The page records "A pop-up boutique of about 25 spray-art canvases … '
               'buy Banksy art for just $60 each".')
        self.assertEqual(e.fabricated_quotes(ans, OBS), [])

    def test_translation_of_english_source_not_checked(self):
        ans = '资料记录了这一安排:“游客只需60美元就能买到Banksy的作品，这是一次性的活动”[R10]。'
        self.assertEqual(e.fabricated_quotes(ans, OBS), [])


class MustItems(unittest.TestCase):
    def test_response_wrapper_removed_like_training(self):
        self.assertEqual(e.answer_text('<response>\nAnswer [R1].\n</response>'), 'Answer [R1].')

    def test_pass(self):
        self.assertEqual(e.must_failures('natural_final', GOOD), [])

    def test_tool_text_fails_format(self):
        self.assertTrue(e.must_failures('natural_final', '[visual_search image="img_1" region="full"]'))

    def test_invented_citation_is_not_a_must_failure(self):
        self.assertEqual(e.must_failures('natural_final', 'Claim [R1, R7].'), [])

    def test_no_answer_fails(self):
        self.assertEqual(e.must_failures('tool_call_cap_censored', ''), ['no_final_answer'])

    def test_quotation_check_is_monitoring_only(self):
        self.assertEqual(e.must_failures('natural_final', GOOD), [])
        self.assertEqual(len(e.fabricated_quotes(GOOD, OBS[:1])), 1)

    def test_ref_map(self):
        self.assertEqual(e.ref_map(OBS), {'R1': ['O0'], 'R2': ['O0'], 'R10': ['O1']})

    def test_observations_from_episode(self):
        episode = {'records': [{'tool': 'text_search', 'observation': 'x', 'source_refs': ['R1']},
                               {'raw_generated': 'bad call', 'format_error': 'x'},
                               {'tool': 'visit', 'observation': 'y'}]}
        self.assertEqual([o['id'] for o in e.observations(episode)], ['O0', 'O2'])


def rubric_verdict(c1='met', c2='unmet', b1='clear'):
    return {'items': {'C1': {'reason': 'r', 'verdict': c1}, 'C2': {'reason': 'r', 'verdict': c2}},
            'penalties': {'B1': {'reason': 'r', 'verdict': b1}}}


class RubricCheck(unittest.TestCase):
    def packet(self):
        return e.rubric_packet(GOOD, ITEM)

    def test_packet_has_no_observations(self):
        self.assertEqual(sorted(self.packet()), ['answer', 'penalties', 'private_reference', 'requirements', 'task'])

    def test_counts(self):
        self.assertEqual(e.rubric_check(rubric_verdict(), self.packet()), (1, 0))
        self.assertEqual(e.rubric_check(rubric_verdict('met', 'met', 'violated'), self.packet()), (2, 1))

    def test_malformed_outputs(self):
        v = rubric_verdict()
        del v['items']['C2']
        self.assertEqual(e.rubric_check(v, self.packet()), (None, None))
        v = rubric_verdict()
        v['items']['C1']['verdict'] = 'partly'
        self.assertEqual(e.rubric_check(v, self.packet()), (None, None))
        v = rubric_verdict()
        v['penalties']['B1']['reason'] = ' '
        self.assertEqual(e.rubric_check(v, self.packet()), (None, None))
        self.assertEqual(e.rubric_check({'items': [], 'penalties': {}}, self.packet()), (None, None))

    def test_no_penalties(self):
        packet = e.rubric_packet(GOOD, dict(ITEM, penalties=[]))
        self.assertEqual(e.rubric_check({'items': rubric_verdict()['items']}, packet), (1, 0))

    def test_clip(self):
        self.assertEqual(e.signed_core_score(0, 3, 2), -1.0)
        self.assertEqual(e.signed_core_score(2, 0, 2), 1.0)


class Comparison(unittest.TestCase):
    def test_packet_keeps_cited_observations_under_their_ids(self):
        p = e.pair_packet({'answer': GOOD, 'observations': OBS},
                          {'answer': 'Banksy [R2] and a handle never returned [R7].', 'observations': OBS})
        self.assertEqual(sorted(p), ['A', 'B', 'task'])
        self.assertEqual([o['id'] for o in p['A']['observations']], ['A:O1'])
        self.assertEqual(p['A']['ref_map'], {'R10': ['A:O1']})
        self.assertEqual([o['id'] for o in p['B']['observations']], ['B:O0'])
        self.assertEqual(p['B']['ref_map'], {'R2': ['B:O0']})

    def test_uncited_answer_shows_no_observations(self):
        p = e.pair_packet({'answer': 'No citations.', 'observations': OBS}, {'answer': GOOD, 'observations': OBS})
        self.assertEqual(p['A']['observations'], [])
        self.assertEqual(p['A']['ref_map'], {})

    def test_winner(self):
        self.assertEqual(e.pair_winner({'reason': 'r', 'winner': 'B'}), 'B')
        self.assertIsNone(e.pair_winner({'reason': 'r', 'winner': 'both'}))
        self.assertIsNone(e.pair_winner({'winner': 'A'}))

    def test_result_needs_both_orders(self):
        self.assertEqual(e.pair_result('A', 'B'), 1)      # i first, then i second
        self.assertEqual(e.pair_result('B', 'A'), -1)
        self.assertEqual(e.pair_result('A', 'A'), 0)      # the first position wins both times
        self.assertEqual(e.pair_result('A', 'tie'), 0)
        self.assertIsNone(e.pair_result(None, 'B'))

    def test_ring(self):
        self.assertEqual(e.pair_ring([3, 0, 5]), [(3, 0), (0, 5), (5, 3)])
        self.assertEqual(e.pair_ring([2, 6]), [(2, 6)])
        self.assertEqual(e.pair_ring([1]), [])

    def test_scores(self):
        edges = e.pair_ring([7, 1, 2, 4, 0])
        P = e.scheduled_scores(edges, [1] * len(edges), 8)
        self.assertAlmostEqual(sum(P), 0.0)
        self.assertEqual(P[3], 0.0)                  # not on the cycle
        self.assertEqual(e.scheduled_scores([(1, 4)], [1], 8)[1], 1.0)   # two candidates: full weight
        self.assertEqual(e.scheduled_scores([(0, 1), (1, 2), (2, 0)], [1, None, -1], 4), [1.0, -0.5, -0.5, 0.0])


if __name__ == '__main__':
    unittest.main()
