import io
import unittest
from contextlib import redirect_stdout

from desktop_entry import _drop_print


class DesktopDropEncodingTests(unittest.TestCase):
    def test_drop_print_survives_gbk_console_for_japanese_path(self):
        buf = io.BytesIO()
        stream = io.TextIOWrapper(buf, encoding='gbk', errors='strict')
        with redirect_stdout(stream):
            _drop_print('desktop drop paths:', "['I:\\\\试用\\\\03.棒読み喘ぎ声リズムレッスン♪.wav']")
        stream.flush()
        out = buf.getvalue().decode('gbk', 'replace')
        self.assertIn('desktop drop paths', out)
        self.assertIn('\\u', out)


if __name__ == '__main__':
    unittest.main()
