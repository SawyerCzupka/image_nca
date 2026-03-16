# tests/test_pool.py
import torch
from image_nca.pool import SamplePool
from image_nca.utils import make_seed, GRID, CHANNEL_N

POOL_SIZE = 16  # small for tests
BATCH_SIZE = 4


def test_pool_init_shape():
    seed = make_seed(1)
    pool = SamplePool(pool_size=POOL_SIZE, seed=seed)
    assert pool.states.shape == (POOL_SIZE, CHANNEL_N, GRID, GRID)


def test_sample_returns_batch():
    seed = make_seed(1)
    pool = SamplePool(pool_size=POOL_SIZE, seed=seed)
    states, indices = pool.sample(BATCH_SIZE)
    assert states.shape == (BATCH_SIZE, CHANNEL_N, GRID, GRID)
    assert len(indices) == BATCH_SIZE


def test_commit_updates_pool():
    seed = make_seed(1)
    pool = SamplePool(pool_size=POOL_SIZE, seed=seed)
    states, indices = pool.sample(BATCH_SIZE)
    new_states = torch.ones_like(states)
    pool.commit(new_states, indices)
    for i, idx in enumerate(indices):
        assert torch.allclose(pool.states[idx], new_states[i])


def test_reseed_worst_replaces_one():
    seed = make_seed(1)
    pool = SamplePool(pool_size=POOL_SIZE, seed=seed)
    states, indices = pool.sample(BATCH_SIZE)
    losses = torch.arange(BATCH_SIZE, dtype=torch.float32)
    states_out = pool.reseed_worst(states, indices, losses, seed)
    # worst loss index (last) should now be seed
    assert torch.allclose(states_out[-1], seed.squeeze(0), atol=1e-6)
