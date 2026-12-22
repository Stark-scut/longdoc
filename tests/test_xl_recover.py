"""Offline checks of recovery rules, with no use of real source files."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.reasoner_rl import xl_recover as repair


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'parts').mkdir()
        self.doc = dict(document_id='doc_000002', file_size_bytes=150000,
                        page_count=10, url='https://example.org/test.pdf')
        self.pdf = b'%PDF-' + b'x' * 149995
        self.original = self.root / 'doc_000002.part'
        self.original.write_bytes(self.pdf[:90000])
        for name, value in [('FILES', self.root), ('ROOT', self.root),
                            ('stopped', lambda: False),
                            ('check', lambda path, doc: {'status': 'ok' if path.read_bytes()==self.pdf else 'version_drift'})]:
            mock = patch.object(repair, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def transfer(self, status, body, cr='bytes 24464-149999/150000', expected_range='bytes=24464-'):
        with patch.object(repair.requests, 'Session') as factory:
            get = factory.return_value.__enter__.return_value.get
            r = get.return_value.__enter__.return_value
            r.url, r.history, r.status_code = self.doc['url'], [], status
            r.headers = {'Content-Range': cr}
            r.iter_content.return_value = iter([body[:131072], body[131072:]])
            result, target = repair.download(self.doc, r.url, self.root, 'environment')
            self.assertEqual(get.call_args.kwargs['headers'].get('Range'), expected_range)
            self.assertEqual(self.original.read_bytes(), self.pdf[:90000])
            if target is None:
                part, = (self.root / 'parts').iterdir()
                self.assertEqual(part.read_bytes(), self.original.read_bytes())
            return result['status']

    def test_resume(self):
        self.assertEqual(self.transfer(206, self.pdf[24464:]), 'ok')

    def test_server_ignores_range(self):
        self.assertEqual(self.transfer(200, self.pdf), 'ok')
        previous, = self.root.glob('*.previous')
        self.assertEqual(previous.read_bytes(), self.original.read_bytes())

    def test_wrong_overlap(self):
        self.assertEqual(self.transfer(206, b'y' * 125536), 'overlap_mismatch')

    def test_wrong_total(self):
        self.assertEqual(self.transfer(206, self.pdf[24464:], 'bytes 24464-149999/151000'), 'range_mismatch')

    def test_retry_without_range_keeps_old_partial(self):
        self.test_wrong_total()
        previous, = (self.root / 'parts').iterdir()
        repair.atomic(self.root/'20261215_123456'/'doc_000002.json', {
            'trials': [{'url': self.doc['url'], 'status': 'range_mismatch'}]})
        self.assertEqual(self.transfer(200, self.pdf, expected_range=None), 'ok')
        self.assertEqual(previous.read_bytes(), self.original.read_bytes())

    def test_html(self):
        self.assertEqual(self.transfer(200, b'<html>no</html>'), 'not_pdf')

    def test_forbidden(self):
        self.assertEqual(self.transfer(403, b''), 'http_error')

    def test_skip_version_and_terms(self):
        for status in ('version_drift', 'terms_review', 'ok'):
            self.assertEqual(repair.candidates(self.doc, {'status': status}), [])


if __name__ == '__main__':
    unittest.main()
