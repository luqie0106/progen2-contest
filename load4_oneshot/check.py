"""Progress check for the one-shot route: one-shot emitted counts, then the K16 iterations."""


def check_oneshot(metrics, oneshot, batch, length, count, k=16):
    assert metrics['kv_fp32']
    assert metrics['generated'] == [count] * batch
    assert metrics['logical_kv_lengths'] == [length + count - 1] * batch
    assert len(oneshot) == batch
    positions = []
    for row in oneshot:
        assert 0 <= row['proposed'] <= count - 1 and 1 <= row['emitted'] <= row['proposed'] + 1
        positions.append(length + row['emitted'] - 1)
    for item in metrics['iterations']:
        assert len(item['rows']) == batch
        for index, row in enumerate(item['rows']):
            active = row.get('active', True)
            assert 0 <= row['accepted'] <= row['candidates'] <= k
            assert row['advanced'] == row['accepted'] + int(active)
            positions[index] += row['advanced']
            assert row['logical_kv_length'] == positions[index]
    assert positions == [length + count - 1] * batch
