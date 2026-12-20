"""CKKS secure aggregation (Section III-C-2), shared by FedAvg (Eq. 1) and the histogram protocol (Eq. 2).

Three roles are kept apart:

* the **clients** encrypt with the public key;
* the **server** holds a public context only. It adds ciphertexts and is unable to decrypt anything;
* the **key holder** owns the secret key and only ever receives the aggregate.

Both federated protocols talk to an *aggregator*, whose ``sum`` takes one vector per client and returns their sum.
``PlainAggregator`` (FL only) and ``CKKSAggregator`` (FL+HE) are interchangeable, so a plaintext run and an encrypted
run differ by nothing else.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from functools import reduce
from typing import Protocol

import numpy as np
import psutil
import tenseal as ts

from .config import CKKSConfig

Payload = list[bytes]  # the serialized ciphertexts (chunks) of one vector


@dataclass(frozen=True)
class RoundCost:
    """What one aggregation round costs, summed over the clients."""

    dimension: int
    chunks: int
    plain_bytes: int
    encrypted_bytes: int
    encrypt_ms: float
    serialize_ms: float
    aggregate_ms: float
    decrypt_ms: float
    rss_rise_mb: float  # growth of the process's resident memory, every ciphertext of the round still alive
    relative_error: float  # ||decrypted - true sum|| / ||true sum||


class Aggregator(Protocol):
    def sum(self, vectors: list[np.ndarray]) -> np.ndarray: ...


class PlainAggregator:
    """FL without encryption: the server sees every client's vector."""

    def sum(self, vectors: list[np.ndarray]) -> np.ndarray:
        return np.sum(vectors, axis=0)


class KeyHolder:
    """Generates the keys and decrypts aggregates. The secret key never leaves this object."""

    def __init__(self, config: CKKSConfig, galois_keys: bool = False):
        self._context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=config.poly_modulus_degree,
            coeff_mod_bit_sizes=config.coeff_mod_bit_sizes,
        )
        self._context.global_scale = 2**config.scale_bits
        if galois_keys:  # only rotations need them, and aggregation has none: generated to measure their cost
            self._context.generate_galois_keys()

    def public_context(self) -> bytes:
        return self._context.serialize(
            save_public_key=True, save_secret_key=False, save_galois_keys=False, save_relin_keys=False
        )

    def decrypt(self, payload: Payload) -> np.ndarray:
        return np.concatenate([ts.ckks_vector_from(self._context, chunk).decrypt() for chunk in payload])


class Client:
    """Encrypts a vector with the public key, in as many ciphertexts as its length requires."""

    def __init__(self, public_context: bytes, slots: int):
        self._context = ts.context_from(public_context)
        self._slots = slots

    def encrypt(self, vector: np.ndarray) -> list[ts.CKKSVector]:
        return [
            ts.ckks_vector(self._context, vector[start : start + self._slots])
            for start in range(0, len(vector), self._slots)
        ]


class Server:
    """Semi-honest aggregator: adds ciphertexts chunk by chunk, with no means of reading them."""

    def __init__(self, public_context: bytes):
        self._context = ts.context_from(public_context)

    def load(self, payload: Payload) -> list[ts.CKKSVector]:
        return [ts.ckks_vector_from(self._context, chunk) for chunk in payload]

    def add(self, uploads: list[list[ts.CKKSVector]]) -> list[ts.CKKSVector]:
        return [reduce(operator.add, chunks) for chunks in zip(*uploads, strict=True)]


class CKKSAggregator:
    """Runs the three roles in one process and records the cost of every round in ``costs``."""

    def __init__(self, config: CKKSConfig):
        self._keys = KeyHolder(config)
        public = self._keys.public_context()
        self._client = Client(public, config.slots)  # the clients share one public context: they hold no secret
        self._server = Server(public)
        self._process = psutil.Process()
        self.costs: list[RoundCost] = []

    def sum(self, vectors: list[np.ndarray]) -> np.ndarray:
        rss = self._process.memory_info().rss
        clock = [time.perf_counter()]
        ciphertexts = [self._client.encrypt(vector) for vector in vectors]
        clock.append(time.perf_counter())
        payloads = [[chunk.serialize() for chunk in chunks] for chunks in ciphertexts]
        uploads = [self._server.load(payload) for payload in payloads]
        clock.append(time.perf_counter())
        total = self._server.add(uploads)
        clock.append(time.perf_counter())
        aggregate = [chunk.serialize() for chunk in total]
        clock.append(time.perf_counter())
        result = self._keys.decrypt(aggregate)
        clock.append(time.perf_counter())

        encrypt, serialize, add, serialize_total, decrypt = np.diff(clock) * 1e3
        truth = np.sum(vectors, axis=0)  # instrumentation only: no role of the protocol can compute this
        self.costs.append(
            RoundCost(
                dimension=len(truth),
                chunks=len(payloads[0]),
                plain_bytes=sum(vector.nbytes for vector in vectors),
                encrypted_bytes=sum(len(chunk) for payload in payloads for chunk in payload),
                encrypt_ms=encrypt,
                serialize_ms=serialize + serialize_total,
                aggregate_ms=add,
                decrypt_ms=decrypt,
                rss_rise_mb=(self._process.memory_info().rss - rss) / 2**20,
                relative_error=float(np.linalg.norm(result - truth) / np.linalg.norm(truth)),
            )
        )
        return result
