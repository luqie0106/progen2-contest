"""Record actual attention binaries while comparing one fixed tile size."""
from fc_out_integration.solution import Solution as Integration
from long_kv_attention.kernel import attention


class TileProbe(Integration):
    tile = 128

    def _observed_attention(self, q, k, v, visible, scale):
        result, self._tile_compiled = attention(q, k, v, self._position, scale=scale, tile=self.tile)
        return result

    def generate(self, prefixes, max_new_tokens):
        if (len(prefixes), int(max_new_tokens)) in ((1, 256), (4, 64)) and getattr(self, '_tile_active', False):
            if self._key == (8, 288):
                self._attention_fn = self.fused_attention
            else:
                self._attention_fn = self._long_attention
            self._tile_active = False
            self._graph = None
        return super().generate(prefixes, max_new_tokens)

    def _allocate(self, batch, capacity):
        super()._allocate(batch, capacity)
        active = (batch, capacity, getattr(self, '_fc_request_tokens', 0)) in (
            (8, 288, 256), (4, 544, 512))
        if active != getattr(self, '_tile_active', False):
            self._graph = None
        self._tile_active = active
        if active:
            self._attention_fn = self._observed_attention


class Tile64(TileProbe):
    tile = 64
