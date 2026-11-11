import io
import re
import unittest
from unittest.mock import patch
import zipfile

from alimeeting import RangeReader, candidate_occurrences, parse_textgrid


def grid(content='金额和呃。', count=1):
    return ('File type = "ooTextFile"\nObject class = "TextGrid"\n'
            'xmin = 0\nxmax = 10\ntiers? <exists>\nsize = 1\nitem []:\n'
            'item [1]:\nclass = "IntervalTier"\nname = "c1"\nxmin = 0\nxmax = 10\n'
            f'intervals: size = {count}\nintervals [1]:\nxmin = 1.25\nxmax = 3.5\ntext = "{content}"\n')


class AnnotationTests(unittest.TestCase):
    def test_utf16_and_escaped_quotes_preserve_original_text(self):
        parsed = parse_textgrid(grid('他说""嗯""，金额和呃。').encode('utf-16'))
        self.assertEqual(parsed['intervals'][0]['text'], '他说"嗯"，金额和呃。')
        candidates = candidate_occurrences(parsed['intervals'][0])
        self.assertEqual([row['candidate_kind'] for row in candidates], ['lexical_homograph_candidate', 'filler_candidate'])
        self.assertTrue(all(not row['boundary_reviewed'] and not row['usage_reviewed'] for row in candidates))
        self.assertTrue(all('start' not in row and 'end' not in row for row in candidates))
        self.assertEqual(candidates[1]['utterance_start'], 1.25)

    def test_other_interjections_are_not_default_filler_labels(self):
        self.assertEqual(candidate_occurrences({'text': '嗯，对啊。', 'start': 0, 'end': 2}), [])
        candidate = candidate_occurrences({'text': '呃。', 'start': 0, 'end': .5})[0]
        self.assertTrue(candidate['isolated_token'])
        self.assertFalse(candidate['boundary_reviewed'])

    def test_incomplete_or_invalid_labels_fail_without_silent_skips(self):
        for invalid in (grid(count=2), grid().replace('xmax = 3.5', 'xmax = 11'),
                        grid().replace('xmin = 1.25', 'xmin = 4'), grid() + 'unparsed content'):
            with self.assertRaises(ValueError):
                parse_textgrid(invalid.encode())


class RangeTests(unittest.TestCase):
    def test_zip_extracts_a_member_without_transferring_the_large_audio(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as archive:
            archive.writestr('audio.wav', b'x' * 1024 * 1024)
            archive.writestr('pilot.TextGrid', grid().encode())
        payload = stream.getvalue()
        def respond(request, timeout):
            first, last = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', request.get_header('Range')).groups())
            response = io.BytesIO(payload[first:last + 1])
            response.status = 206
            response.headers = {'Content-Range': f'bytes {first}-{last}/{len(payload)}', 'ETag': 'fixed'}
            return response
        with patch('urllib.request.urlopen', side_effect=respond):
            remote = RangeReader('https://example.invalid/public.zip', len(payload), budget=65536)
            with zipfile.ZipFile(remote) as archive:
                self.assertEqual(archive.read('pilot.TextGrid'), grid().encode())
            self.assertLess(remote.transferred, 65536)

    def test_ignored_ranges_and_over_budget_reads_are_rejected(self):
        remote = RangeReader('https://example.invalid/public.zip', 1000, budget=20)
        with patch('urllib.request.urlopen') as open_url:
            with self.assertRaises(ValueError):
                remote.read()
            open_url.assert_not_called()
        response = io.BytesIO(b'full archive')
        response.status = 200
        response.headers = {}
        with patch('urllib.request.urlopen', return_value=response):
            with self.assertRaises(ValueError):
                remote.read(10)
        self.assertEqual(remote.transferred, 0)
        self.assertEqual(remote.tell(), 0)


if __name__ == '__main__':
    unittest.main()
