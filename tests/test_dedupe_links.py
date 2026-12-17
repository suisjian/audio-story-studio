import unittest

from app import dedupe, pipeline


def _item(rel, sha, size=2048, dur=10.0):
    return {'rel': rel, 'path': '/x/' + rel, 'size': size, 'duration': dur,
            'channels': 2, 'sample_rate': 44100, 'codec': 'pcm_s16le', 'bit_rate': 1411000,
            'sha256': sha}


class DedupeLinkIndexTests(unittest.TestCase):
    def test_link_member_is_group_local_index(self):
        # global indices 1,2 form a duplicate group of only 2 members; a global
        # index of 2 would overflow the 2-element members list.
        items = [_item('a.wav', 'aaa', dur=100.0), _item('b.wav', 'bbb'), _item('c.wav', 'bbb')]
        groups = dedupe.build_groups(items, ffmpeg='')
        dup = [g for g in groups if len(g['members']) == 2]
        self.assertEqual(len(dup), 1)
        g = dup[0]
        self.assertEqual(len(g['links']), 1)
        for l in g['links']:
            self.assertTrue(0 <= l['member'] < len(g['members']), l)
        # pipeline mapping must not raise and must resolve to a real member rel
        links = pipeline._dup_links(g)
        self.assertEqual(len(links), 1)
        self.assertIn(links[0]['rel'], [m['rel'] for m in g['members']])

    def test_dup_links_tolerates_legacy_out_of_range(self):
        g = {'members': [{'rel': 'a.wav'}, {'rel': 'b.wav'}],
             'links': [{'member': 5, 'similarity': 1.0, 'kind': 'exact'},
                       {'member': 1, 'similarity': 0.9, 'kind': 'fingerprint'},
                       {'member': 'bad', 'similarity': None, 'kind': 'x'}]}
        links = pipeline._dup_links(g)
        self.assertEqual([l['rel'] for l in links], ['b.wav'])


if __name__ == '__main__':
    unittest.main()
