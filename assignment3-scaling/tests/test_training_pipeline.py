import json
import math
import tempfile
import unittest
from array import array
from pathlib import Path

import torch

from cs336_scaling.dataset import TokenDataset, get_batch
from cs336_scaling.evaluate import evaluate_checkpoint
from cs336_scaling.generate import decode_ids, generate_ids, load_model_for_generation
from cs336_scaling.model import BasicsTransformerLM
from cs336_scaling.prepare_data import prepare_byte_data
from cs336_scaling.train import TrainConfig, train_model


def read_uint16_tokens(path: Path) -> list[int]:
    arr = array("H")
    arr.frombytes(path.read_bytes())
    return arr.tolist()


class TestPrepareData(unittest.TestCase):
    def test_byte_tokens_with_eot_and_chunk_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            text_path = tmp_path / "input.txt"
            text_path.write_text("abc<|endoftext|>hello", encoding="utf-8")
            out_path = tmp_path / "tokens.bin"

            stats = prepare_byte_data(
                text_path,
                out_path,
                eot_token="<|endoftext|>",
                chunk_chars=2,  # force the special token across chunk boundaries
            )

            expected = list(b"abc") + [256] + list(b"hello")
            self.assertEqual(stats["tokens"], len(expected))
            self.assertEqual(stats["vocab_size"], 257)
            self.assertEqual(stats["train_tokens"], len(expected))
            self.assertIsNone(stats["val_output"])
            self.assertEqual(read_uint16_tokens(out_path), expected)

    def test_val_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            text_path = tmp_path / "input.txt"
            text_path.write_text("0123456789", encoding="utf-8")
            out_path = tmp_path / "tokens.bin"

            stats = prepare_byte_data(
                text_path, out_path, val_fraction=0.2
            )

            self.assertEqual(stats["tokens"], 10)
            self.assertEqual(stats["train_tokens"], 8)
            self.assertEqual(stats["val_tokens"], 2)
            self.assertEqual(stats["vocab_size"], 256)
            val_path = Path(stats["val_output"])
            self.assertTrue(val_path.is_file())
            self.assertEqual(
                read_uint16_tokens(out_path), list(b"01234567")
            )
            self.assertEqual(read_uint16_tokens(val_path), list(b"89"))

    def test_max_chars(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            text_path = tmp_path / "input.txt"
            text_path.write_text("abcdefghij", encoding="utf-8")
            out_path = tmp_path / "tokens.bin"
            stats = prepare_byte_data(text_path, out_path, max_chars=4)
            self.assertEqual(stats["chars"], 4)
            self.assertEqual(read_uint16_tokens(out_path), list(b"abcd"))


class TestTokenDataset(unittest.TestCase):
    def test_get_batch_shifts_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokens.bin"
            with open(path, "wb") as f:
                array("H", range(21)).tofile(f)

            with TokenDataset(path) as dataset:
                self.assertEqual(len(dataset), 21)
                self.assertEqual(dataset[0], 0)
                self.assertEqual(dataset[-1], 20)

                generator = torch.Generator().manual_seed(0)
                x, y = get_batch(
                    dataset,
                    batch_size=3,
                    context_length=5,
                    generator=generator,
                )
                self.assertEqual(x.shape, (3, 5))
                self.assertEqual(y.shape, (3, 5))
                self.assertTrue(torch.equal(y[:, :-1], x[:, 1:]))
                self.assertTrue(torch.equal(y[:, -1], x[:, -1] + 1))
                self.assertTrue(int(x.max()) <= 19)
                self.assertTrue(int(y.max()) <= 20)

    def test_context_too_long_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokens.bin"
            with open(path, "wb") as f:
                array("H", range(10)).tofile(f)
            with TokenDataset(path) as dataset:
                with self.assertRaises(ValueError):
                    get_batch(dataset, batch_size=1, context_length=10)

    def test_decode_byte_and_eot_ids(self):
        self.assertEqual(decode_ids(list(b"hi")), "hi")
        self.assertEqual(decode_ids(list(b"a") + [256] + list(b"b")), "a<|endoftext|>b")


class TestTrainingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmp = Path(cls._tmp.name)

        text_path = cls.tmp / "tiny.txt"
        text_path.write_text(
            "hello world this is a tiny language model test. " * 200,
            encoding="utf-8",
        )
        cls.train_path = cls.tmp / "tiny_train.uint16.bin"
        cls.val_path = cls.tmp / "tiny_val.uint16.bin"
        cls.prep_stats = prepare_byte_data(
            text_path,
            cls.train_path,
            val_fraction=0.1,
            val_output_path=cls.val_path,
        )
        cls.out_dir = cls.tmp / "run"

        cls.base_cfg = TrainConfig(
            train_data=str(cls.train_path),
            val_data=str(cls.val_path),
            vocab_size=256,
            context_length=16,
            d_model=32,
            num_layers=1,
            num_heads=4,
            d_ff=64,
            batch_size=4,
            max_steps=20,
            lr=3e-3,
            min_lr=3e-4,
            warmup_steps=2,
            log_every=5,
            eval_every=10,
            eval_batches=2,
            seed=0,
            device="cpu",
            out_dir=str(cls.out_dir),
        )
        cls.result = train_model(cls.base_cfg)

    def test_training_reduces_loss(self):
        first = self.result["first_train_loss"]
        final = self.result["final_train_loss"]
        self.assertIsNotNone(first)
        self.assertIsNotNone(final)
        self.assertLess(final, first)
        self.assertTrue(torch.isfinite(torch.tensor(final)))

    def test_metrics_and_checkpoints_written(self):
        self.assertEqual(self.result["steps"], 20)
        self.assertEqual(len(self.result["val_losses"]), 2)
        self.assertIsNotNone(self.result["best_checkpoint"])

        metrics_path = Path(self.result["metrics_path"])
        self.assertTrue(metrics_path.is_file())
        lines = [
            line
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(any('"type": "train"' in line for line in lines))
        self.assertTrue(any('"type": "eval"' in line for line in lines))
        train_records = [
            json.loads(line)
            for line in lines
            if json.loads(line).get("type") == "train"
        ]
        self.assertTrue(train_records)
        for record in train_records:
            self.assertIn("grad_norm", record)
            self.assertIn("loss_ema", record)
            self.assertTrue(math.isfinite(record["grad_norm"]))
            self.assertGreaterEqual(record["grad_norm"], 0.0)
            self.assertTrue(math.isfinite(record["loss_ema"]))

        final_ckpt = Path(self.result["final_checkpoint"])
        self.assertTrue((final_ckpt / "model_config.json").is_file())
        self.assertTrue((final_ckpt / "model.pt").is_file())
        self.assertTrue((final_ckpt / "train_state.pt").is_file())

    def test_evaluate_checkpoint(self):
        result = evaluate_checkpoint(
            self.result["final_checkpoint"],
            self.val_path,
            batch_size=4,
            context_length=16,
            max_tokens=4 * 16 * 2,
            device="cpu",
        )
        self.assertEqual(result["batches"], 2)
        self.assertEqual(result["tokens"], 4 * 16 * 2)
        self.assertGreater(result["loss"], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(result["loss"])))
        self.assertGreater(result["perplexity"], 1.0)

    def test_checkpoint_loads_and_generates(self):
        final_ckpt = Path(self.result["final_checkpoint"])
        model, device = load_model_for_generation(final_ckpt, "cpu")
        self.assertIsInstance(model, BasicsTransformerLM)
        self.assertEqual(model.config["vocab_size"], 256)

        prompt_ids = list(b"hello")
        generated = generate_ids(
            model,
            prompt_ids,
            max_new_tokens=8,
            temperature=1e-3,
            top_k=1,
            device=device,
        )
        self.assertLessEqual(len(generated), 8)
        self.assertTrue(all(0 <= tok < 256 for tok in generated))
        text = decode_ids(prompt_ids + generated)
        self.assertIsInstance(text, str)
        self.assertTrue(text.startswith("hello"))

    def test_moe_training_checkpoint_and_evaluation(self):
        cfg = TrainConfig(
            train_data=str(self.train_path),
            val_data=str(self.val_path),
            vocab_size=256,
            context_length=16,
            d_model=32,
            num_layers=1,
            num_heads=4,
            d_ff=64,
            moe_num_experts=4,
            moe_top_k=2,
            moe_aux_loss_coef=0.01,
            batch_size=4,
            max_steps=3,
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=1,
            log_every=1,
            eval_every=3,
            eval_batches=1,
            seed=0,
            device="cpu",
            out_dir=str(self.tmp / "run_moe"),
        )
        result = train_model(cfg)
        self.assertIsNotNone(result["final_train_loss"])
        self.assertIsNotNone(result["final_aux_loss"])
        self.assertTrue(
            torch.isfinite(torch.tensor(result["final_train_loss"]))
        )

        final_ckpt = Path(result["final_checkpoint"])
        self.assertTrue((final_ckpt / "model_config.json").is_file())
        loaded = BasicsTransformerLM.from_pretrained(str(final_ckpt))
        self.assertEqual(loaded.config.get("moe_num_experts"), 4)
        self.assertEqual(loaded.config.get("moe_top_k"), 2)

        metrics_text = Path(result["metrics_path"]).read_text(
            encoding="utf-8"
        )
        self.assertIn('"aux_loss"', metrics_text)
        train_records = [
            json.loads(line)
            for line in metrics_text.splitlines()
            if line.strip() and json.loads(line).get("type") == "train"
        ]
        self.assertEqual(len(train_records), 3)
        expected_ema = None
        for record in train_records:
            self.assertGreaterEqual(record["grad_norm"], 0.0)
            if expected_ema is None:
                expected_ema = record["loss"]
            else:
                expected_ema = 0.1 * record["loss"] + 0.9 * expected_ema
            self.assertAlmostEqual(record["loss_ema"], expected_ema, places=6)
        self.assertAlmostEqual(
            result["final_loss_ema"], expected_ema, places=6
        )
        self.assertAlmostEqual(
            result["final_grad_norm"], train_records[-1]["grad_norm"], places=6
        )

        ev = evaluate_checkpoint(
            final_ckpt,
            self.val_path,
            batch_size=2,
            context_length=16,
            max_tokens=32,
            device="cpu",
        )
        self.assertTrue(torch.isfinite(torch.tensor(ev["loss"])))

    def test_resume_from_checkpoint(self):
        resume_cfg = TrainConfig(
            train_data=str(self.train_path),
            val_data=str(self.val_path),
            vocab_size=256,
            context_length=16,
            d_model=32,
            num_layers=1,
            num_heads=4,
            d_ff=64,
            batch_size=4,
            max_steps=22,
            lr=3e-3,
            min_lr=3e-4,
            warmup_steps=2,
            log_every=5,
            eval_every=10,
            eval_batches=2,
            seed=0,
            device="cpu",
            out_dir=str(self.tmp / "run_resume"),
            resume=self.result["final_checkpoint"],
        )
        resumed = train_model(resume_cfg)
        self.assertEqual(resumed["steps"], 22)
        state = torch.load(
            Path(resumed["final_checkpoint"]) / "train_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        self.assertEqual(state["step"], 22)


if __name__ == "__main__":
    unittest.main()
