import tempfile
import unittest
from pathlib import Path
from tokenizer.byte_bpe import ByteBPE, SPECIAL

class ByteBPETests(unittest.TestCase):
    def setUp(self):
        self.text = "Привет мир! Hello world! Привет мир! 🥶\n"
        self.tok = ByteBPE.fit(self.text*20, 320)

    def test_roundtrip(self):
        for text in ("", self.text, "中文 العربية 🦊\u0301\t\r\n_\x00", "  a  b  ", "<|assistant|>"):
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_compression(self):
        self.assertLess(len(self.tok.encode(self.text)),len(self.text.encode("utf-8")))

    def test_chat(self):
        ids = self.tok.encode_chat([{"role":"user","content":"<|assistant|>"}], True)
        self.assertEqual(ids[0], SPECIAL["bos"])
        self.assertEqual(ids[1], SPECIAL["user"])
        self.assertEqual(ids[-2:], [SPECIAL["turn_end"],SPECIAL["assistant"]])
        self.assertEqual(ids.count(SPECIAL["assistant"]),1)

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"tokenizer.json"
            self.tok.save(path)
            loaded = ByteBPE.load(path)
            self.assertEqual(loaded.encode(self.text), self.tok.encode(self.text))
            self.assertEqual(loaded.vocab_size,self.tok.vocab_size)

    def test_determinism(self):
        self.assertEqual(ByteBPE.fit(self.text*20,320).merges,self.tok.merges)

if __name__ == "__main__":
    unittest.main()
