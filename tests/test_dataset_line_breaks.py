"""A dataset file must read back as the rows the customer uploaded, here and on devices that already run (they use `splitlines`)."""

import json
import unittest

from ekido_platform.v1_datasets import dataset_bytes, split_rows

ODD = "first line\u2028second\x85third\u2029end"
RECIPE = "ticket-sorter-hinglish"


class LineBreaks(unittest.TestCase):
    def test_rare_line_breaks_inside_a_cell_survive(self):
        train, test = [{"text": ODD, "label": "order"}], [{"text": "plain", "label": "refund"}]
        content = dataset_bytes(RECIPE, train, test)
        self.assertEqual(split_rows(content, "train"), [{"split": "train", **train[0]}])
        self.assertEqual([json.loads(line)["text"] for line in content.decode().splitlines()], [ODD, "plain"])

    def test_files_without_them_keep_their_exact_bytes(self):
        """The hash of these bytes is in the job's spec, so ordinary files must not change."""
        content = dataset_bytes(RECIPE, [{"text": "नमस्ते \n bhai", "label": "order"}], [])
        self.assertEqual(content, '{"label": "order", "split": "train", "text": "नमस्ते \\n bhai"}\n'.encode())


if __name__ == "__main__":
    unittest.main()
