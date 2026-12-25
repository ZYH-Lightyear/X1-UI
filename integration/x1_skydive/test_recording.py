import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recording


class RecordingTest(unittest.TestCase):
    def test_retry_and_finish(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(recording, 'DIRECTORY', Path(tmp)), patch('shutil.which', return_value=None):
            name = recording.create()['name']
            chunk = b'\x1a\x45\xdf\xa3abc'
            for _ in range(2):
                self.assertEqual(recording.save(name, 0, chunk)['offset'], len(chunk))
            for offset, data in [(0, chunk[:-1]+b'd'), (8, b'd'), (6, b'')]:
                with self.assertRaises(ValueError):
                    recording.save(name, offset, data)
            recording.save(name, 7, b'd')
            result = recording.save(name, 8, b'')
            self.assertEqual(result, recording.save(name, 8, b''))
            self.assertEqual(Path(result['path']).read_bytes(), chunk+b'd')
