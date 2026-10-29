#!/usr/bin/env python3
"""CPU checks for the layout probe's operands; no hardware timing claims."""
import unittest
import torch
from probe_kv_layout import operations, tensor_info


class LayoutChecks(unittest.TestCase):
    @torch.inference_mode()
    def test_realistic_shapes_preserve_values_and_strides(self):
        for batch, capacity, length in ((1, 287, 33), (8, 287, 160), (4, 575, 513)):
            with self.subTest(batch=batch, capacity=capacity, length=length):
                key = torch.randn(batch, 16, capacity, 96)[:, :, :length, :]
                value = torch.randn_like(key.contiguous())
                buffer = torch.empty(batch, 16, capacity, 96)
                buffer[:, :, :length, :].copy_(value)
                value = buffer[:, :, :length, :]
                query = torch.randn(batch, 16, 1, 96)
                weights = torch.randn(batch, 16, 1, length)
                metadata = tensor_info(key)
                self.assertFalse(metadata["contiguous"])
                self.assertEqual(metadata["stride"], [16 * capacity * 96, capacity * 96, 96, 1])
                tests = operations(torch, query, key, value, weights)
                for first, second in (("original_QK", "packed_QK"), ("original_AV", "packed_AV")):
                    torch.testing.assert_close(tests[first](), tests[second](), rtol=0, atol=0)
                for first, second in zip(tests["original_QK_AV"](), tests["packed_QK_AV_including_pack"]()):
                    torch.testing.assert_close(first, second, rtol=0, atol=0)
                packed_key, packed_value = tests["pack_KV"]()
                self.assertTrue(packed_key.is_contiguous())
                self.assertTrue(packed_value.is_contiguous())
                self.assertNotEqual(packed_key.data_ptr(), key.data_ptr())
                torch.testing.assert_close(packed_key, key, rtol=0, atol=0)
                self.assertEqual(tensor_info(key), metadata)

    def test_already_contiguous_inputs_do_not_require_packing(self):
        key, value = torch.randn(1, 16, 33, 96), torch.randn(1, 16, 33, 96)
        tests = operations(torch, torch.randn(1, 16, 1, 96), key, value, torch.randn(1, 16, 1, 33))
        k, v = tests["pack_KV"]()
        self.assertEqual(k.data_ptr(), key.data_ptr())
        self.assertEqual(v.data_ptr(), value.data_ptr())


if __name__ == "__main__":
    unittest.main()
