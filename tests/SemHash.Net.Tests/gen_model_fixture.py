"""Generate an original tiny model and compare through real Python Model2Vec and SemHash."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMIT = "c9fb22432be95adfc471964c59dcf2ce7fe07dfd"
assert subprocess.check_output(["git", "-C", str(ROOT / ".upstream"), "rev-parse", "HEAD"], text=True).strip() == COMMIT
sys.path[:0] = [str(ROOT / ".upstream"), str(ROOT / ".oracle-deps")]
import numpy as np
from model2vec import StaticModel
import model2vec
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from semhash import SemHash

folder = pathlib.Path(__file__).parent / "fixtures" / "tiny-model"
folder.mkdir(parents=True, exist_ok=True)
vocab = {word: i for i, word in enumerate(["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]", "cat", "kitten", "dog", "hello", "world"])}
tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
tokenizer.save(str(folder / "tokenizer.json"))
embeddings = np.zeros((10, 4), dtype=np.float32)
embeddings[5:] = [[1, 0, 0, 0], [0.95, 0.05, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
save_file({"embeddings": embeddings}, str(folder / "model.safetensors"))
(folder / "config.json").write_text(json.dumps({"normalize": True, "model_type": "model2vec"}, indent=2) + "\n")
model = StaticModel.from_pretrained(folder)
records = ["cat", "kitten", "dog", "cat", "", "unrecognized", "HELLO world"]
index = SemHash.from_records(records, model=model, ann_backend="basic")
result = index.self_deduplicate(0.9)
oracle = dict(commit=COMMIT, model2vec=model2vec.__version__, numpy=np.__version__,
              records=records, embeddings=model.encode(records).tolist(), selected=result.selected,
              filtered=[dict(record=x.record, duplicate_of=x.duplicate_of, score=x.score, exact=x.exact) for x in result.filtered])
(folder.parent / "model-oracle.json").write_text(json.dumps(oracle, indent=2) + "\n")
print("Wrote original tiny-model fixture and real Python inference oracle")
