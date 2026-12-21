# 端到端测试：训练若干步，再验证保存、加载和生成链路。
import math;
import random;
import sys;
import tempfile;
from pathlib import Path;

sys.path.insert(0, str(Path(__file__).resolve().parents[1]));

from notebook_loader import load_notebook_definitions;
from pyamdai.tensor import Engine;
from pyamdai.trainer import Trainer;

_notebook_definitions = load_notebook_definitions();
TransformerLM = _notebook_definitions["TransformerLM"];
list_corpus_files = _notebook_definitions["list_corpus_files"];
build_vocab_from_files = _notebook_definitions["build_vocab_from_files"];
encode_compact = _notebook_definitions["encode_compact"];
generate = _notebook_definitions["generate"];


def main():
    text = "天地玄黄，宇宙洪荒。日月盈昃，辰宿列张。" * 12;
    with tempfile.TemporaryDirectory() as directory:
        corpus = Path(directory) / "corpus.txt";
        corpus.write_text(text, encoding="utf-8");
        vocab, token_to_id = build_vocab_from_files(list_corpus_files(directory));
        ids = encode_compact(text, token_to_id, "H" if len(vocab) < 65536 else "I");
        with Engine() as engine:
            model = TransformerLM(engine, 8, 16, 2, 1, 32, len(vocab));
            before = model.export_weights(engine);
            trainer = Trainer(engine, model.parameters(), 2e-3, 2);
            generator = random.Random(7);
            final_loss = 0.0;
            for step in range(1, 7):
                trainer.zero_grad(engine);
                mean_loss = 0.0;
                for _ in range(2):
                    start = generator.randrange(len(ids) - model.context - 1);
                    window = ids[start:start + model.context];
                    targets = ids[start + 1:start + model.context + 1];
                    index = engine.from_host([float(value) for value in window], model.context, 1);
                    target = engine.from_host([float(value) for value in targets], model.context, 1);
                    logits = model.forward(engine, index);
                    probs, losses = engine.softmax_ce_forward(logits, target);
                    mean_loss += sum(engine.to_host(losses)) / model.context / 2;
                    dlogits = engine.softmax_ce_backward(probs, target);
                    engine.scale(dlogits, 0.5);
                    model.backward(engine, dlogits);
                trainer.update(engine, step, 6);
                final_loss = mean_loss;
            assert math.isfinite(final_loss), "训练损失出现非有限值。";
            after = model.export_weights(engine);
            assert any(abs(a - b) > 1e-8 for a, b in zip(before, after)), "训练后权重没有变化。";
            print(f"[训练] 6 步完成，最终损失 {final_loss:.4f}！");
            path = Path(directory) / "tiny_model.bin";
            model.save(engine, path, vocab);
            loaded, loaded_vocab = TransformerLM.load(engine, path);
            assert loaded_vocab == vocab, "加载后的词表不一致。";
            loaded_weights = loaded.export_weights(engine);
            assert max(abs(a - b) for a, b in zip(after, loaded_weights)) == 0.0, "保存加载前后权重不一致。";
            generated = generate(loaded, engine, ids, 12, 0.8);
            assert len(generated) == 12, "生成字符数不正确。";
            assert all(0 <= value < len(vocab) for value in generated), "生成编号超出词表。";
            print("[模型] 保存、加载与 12 字符生成均正常！");
    print("✅ 端到端训练测试通过！");
    return 0;


if __name__ == "__main__":
    raise SystemExit(main());
