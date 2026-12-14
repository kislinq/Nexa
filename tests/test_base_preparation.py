import tempfile
import unittest
import zipfile
from pathlib import Path
from tokenizer.byte_bpe import ByteBPE
from training.train_nexa import file_tokens
from training.train_tokenizer import sample_corpus
from training.prepare_base import import_corpus


class BasePreparationTest(unittest.TestCase):
    def test_stream_matches_whole_text(self):
        text = "Привет hello   world!\n\n123 _猫 café — тест.\n" * 10
        tok = ByteBPE.fit(text, 300, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.txt"
            path.write_text(text, encoding="utf-8")
            for size in (1, 2, 3, 7, 31, 100):
                self.assertEqual(list(file_tokens(path, tok, size)), tok.encode(text))

    def test_import_only_expected_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "data.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("data/train.txt", "hello")
                z.writestr("data/val.txt", "world")
                z.writestr("../bad.txt", "no")
            import_corpus(archive, root)
            import_corpus(archive, root)
            self.assertEqual((root / "data/train.txt").read_text(), "hello")
            self.assertFalse((root.parent / "bad.txt").exists())
            (root / "data/train.txt").write_text("different")
            with self.assertRaises(FileExistsError):
                import_corpus(archive, root)
            import_corpus(archive, root, replace=True)
            self.assertEqual((root / "data/train.txt").read_text(), "hello")

    def test_sampling_is_distributed_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.txt"
            path.write_text("Русский " * 20000 + "English " * 20000, encoding="utf-8")
            a = sample_corpus(path, 32000)
            self.assertEqual(a, sample_corpus(path, 32000))
            self.assertLessEqual(len(a), 32000)
            self.assertIn("Русский", a)
            self.assertIn("English", a)


if __name__ == "__main__":
    unittest.main()
