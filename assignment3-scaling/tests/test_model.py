import json
import tempfile
import unittest
from pathlib import Path

import torch

from cs336_scaling.model import BasicsTransformerLM


def make_model(**overrides):
    config = dict(
        vocab_size=50,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=128,
    )
    config.update(overrides)
    return BasicsTransformerLM(**config)


class TestBasicsTransformerLM(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = make_model()
        self.model.eval()
        self.x = torch.randint(0, 50, (2, 16))

    def test_forward_shape_and_dtype(self):
        y = self.model(self.x)
        self.assertEqual(y.shape, (2, 16, 50))
        self.assertEqual(y.dtype, torch.float32)

    def test_parameter_counts(self):
        total = sum(p.numel() for p in self.model.parameters())
        nonemb = self.model.get_num_params()
        self.assertEqual(nonemb, 26656)
        self.assertEqual(total, 28768)
        self.assertEqual(self.model.get_num_params(non_embedding=False), total)

    def test_causality(self):
        y = self.model(self.x)
        x2 = self.x.clone()
        x2[0, 5] = (x2[0, 5] + 1) % 50
        y2 = self.model(x2)
        # Changing position 5 must not affect earlier positions.
        self.assertTrue(torch.allclose(y[0, :5], y2[0, :5]))
        # ...and should affect position 5 and later.
        self.assertFalse(torch.allclose(y[0, 5:], y2[0, 5:]))

    def test_context_length_limit(self):
        too_long = torch.randint(0, 50, (1, 17))
        with self.assertRaises(IndexError):
            self.model(too_long)

    def test_generate_shape(self):
        g = self.model.generate(self.x[0, :4], max_new_tokens=5)
        self.assertEqual(g.shape, (1, 5))
        self.assertTrue(g.dtype in (torch.int64, torch.long))

    def test_generate_top_k_one_picks_argmax(self):
        x = self.x[:1, :4]
        prompt_logits = self.model(x)[:, -1]
        expected = prompt_logits.argmax(dim=-1)
        g = self.model.generate(
            self.x[0, :4], max_new_tokens=1, temperature=1e-3, top_k=1
        )
        self.assertEqual(int(g[0, 0]), int(expected[0]))

    def test_generate_stops_at_eos(self):
        x = self.x[:1, :4]
        expected_eos = int(self.model(x)[:, -1].argmax(dim=-1)[0])
        g = self.model.generate(
            self.x[0, :4],
            max_new_tokens=5,
            temperature=1e-3,
            top_k=1,
            eos_token_id=expected_eos,
        )
        self.assertEqual(g.shape, (1, 0))

    def test_gradient_flows_to_all_parameters(self):
        self.model.train()
        loss = self.model(self.x).mean()
        loss.backward()
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"missing grad for {name}")

    def test_dropout_is_disabled_in_eval(self):
        model = make_model(attn_pdrop=0.5, residual_pdrop=0.5)
        model.eval()
        with torch.no_grad():
            y1 = model(self.x)
            y2 = model(self.x)
        self.assertTrue(torch.allclose(y1, y2))

    def test_moe_forward_aux_and_params(self):
        torch.manual_seed(0)
        dense = make_model()
        moe = make_model(moe_num_experts=4, moe_top_k=2)
        moe.eval()
        logits, aux_loss = moe.forward_with_aux(self.x)
        self.assertEqual(logits.shape, (2, 16, 50))
        self.assertEqual(aux_loss.ndim, 0)
        self.assertTrue(torch.isfinite(aux_loss))
        self.assertTrue(torch.allclose(moe(self.x), logits))

        self.assertGreater(moe.get_num_params(), dense.get_num_params())
        self.assertLess(moe.get_num_active_params(), moe.get_num_params())
        self.assertGreater(
            moe.get_num_active_params(), dense.get_num_params()
        )

    def test_moe_causality(self):
        torch.manual_seed(0)
        moe = make_model(moe_num_experts=4, moe_top_k=2)
        moe.eval()
        y = moe(self.x)
        x2 = self.x.clone()
        x2[0, 5] = (x2[0, 5] + 1) % 50
        y2 = moe(x2)
        self.assertTrue(torch.allclose(y[0, :5], y2[0, :5]))
        self.assertFalse(torch.allclose(y[0, 5:], y2[0, 5:]))

    def test_moe_router_grad_and_validation(self):
        torch.manual_seed(0)
        moe = make_model(moe_num_experts=4, moe_top_k=2)
        logits, aux_loss = moe.forward_with_aux(self.x)
        (logits.mean() + 0.01 * aux_loss).backward()
        for layer in moe.layers:
            router_grad = layer.ffn.router.weight.grad
            self.assertIsNotNone(router_grad)
            self.assertGreater(float(router_grad.abs().sum()), 0.0)
        with self.assertRaises(ValueError):
            make_model(moe_num_experts=2, moe_top_k=3)
        with self.assertRaises(ValueError):
            make_model(moe_num_experts=0)

    def test_moe_save_load_round_trip(self):
        torch.manual_seed(0)
        moe = make_model(moe_num_experts=4, moe_top_k=2)
        moe.eval()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "model_config.json").write_text(
                json.dumps(moe.config)
            )
            torch.save(moe.state_dict(), tmp_path / "model.pt")
            loaded = BasicsTransformerLM.from_pretrained(str(tmp_path))
            loaded.eval()
            self.assertEqual(loaded.config["moe_num_experts"], 4)
            self.assertEqual(loaded.config["moe_top_k"], 2)
            with torch.no_grad():
                y1 = moe(self.x)
                y2 = loaded(self.x)
            self.assertTrue(torch.allclose(y1, y2, atol=1e-6))

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "model_config.json").write_text(
                json.dumps(self.model.config)
            )
            torch.save(self.model.state_dict(), tmp_path / "model.pt")

            loaded = BasicsTransformerLM.from_pretrained(str(tmp_path))
            loaded.eval()

            with torch.no_grad():
                y1 = self.model(self.x)
                y2 = loaded(self.x)
            self.assertTrue(torch.allclose(y1, y2, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
