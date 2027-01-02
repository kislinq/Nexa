import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

class PipelineTest(unittest.TestCase):
    def run_module(self, module, *args):
        result = subprocess.run([sys.executable,"-m",module,*map(str,args)],capture_output=True,text=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+"\n"+result.stderr)
        return result.stdout

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train,val,out = root/"train.txt",root/"val.txt",root/"run"
            tok = out/"tokenizer.json"
            train.write_text("Привет! Hello world. Тест модели.\n"*30,encoding="utf-8")
            val.write_text("Привет world! Проверка.\n"*20,encoding="utf-8")
            self.run_module("training.train_tokenizer","--input",train,"--output",tok,"--vocab-size",280)
            args = ["--train",train,"--val",val,"--out",out,"--tokenizer",tok,
                    "--steps",2,"--batch",1,"--length",16,"--context",32,
                    "--dim",32,"--layers",1,"--heads",4,"--kv-heads",2,"--hidden",64,
                    "--accum",1,"--eval-every",1,"--eval-batches",1,"--threads",1,"--warmup",1]
            self.run_module("training.train_nexa",*args)
            self.assertTrue((out/"best.pt").is_file())
            self.assertTrue((out/"latest.pt").is_file())
            self.run_module("training.train_nexa",*args,"--resume")
            result = self.run_module("inference.generate","--checkpoint",out/"best.pt",
                                     "--tokenizer",tok,"--prompt","Привет","--tokens",4,
                                     "--temperature",0,"--threads",1)
            self.assertTrue(result.startswith("Привет"))

if __name__ == "__main__":
    unittest.main()
