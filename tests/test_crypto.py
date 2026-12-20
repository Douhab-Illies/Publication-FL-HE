import numpy as np
import pytest

from flhe.crypto import CKKSAggregator, Client, KeyHolder, Server


@pytest.mark.parametrize(("dimension", "chunks"), [(37, 1), (4_096, 1), (4_481, 2)])
def test_encrypted_sum_equals_plaintext_sum(config, dimension, chunks):
    vectors = list(np.random.default_rng(0).normal(0, 0.01, (5, dimension)))
    aggregator = CKKSAggregator(config.ckks)
    np.testing.assert_allclose(aggregator.sum(vectors), np.sum(vectors, axis=0), atol=1e-6)
    cost = aggregator.costs[0]
    assert (cost.dimension, cost.chunks) == (dimension, chunks)
    assert cost.plain_bytes == 5 * 8 * dimension
    assert cost.encrypted_bytes / 1024 == pytest.approx(1_618 * chunks, rel=0.01)  # Table IV


def test_server_cannot_decrypt(config):
    keys = KeyHolder(config.ckks)
    public = keys.public_context()
    server = Server(public)
    upload = server.load([c.serialize() for c in Client(public, config.ckks.slots).encrypt(np.array([1.0, 2.0]))])
    total = server.add([upload, upload])
    with pytest.raises(ValueError, match="secret_key"):
        upload[0].decrypt()
    with pytest.raises(ValueError, match="secret_key"):
        total[0].decrypt()
    np.testing.assert_allclose(keys.decrypt([c.serialize() for c in total]), [2.0, 4.0], atol=1e-6)


def test_encryption_is_randomized(config):
    client = Client(KeyHolder(config.ckks).public_context(), config.ckks.slots)
    vector = np.array([1.0, 2.0])
    assert client.encrypt(vector)[0].serialize() != client.encrypt(vector)[0].serialize()
