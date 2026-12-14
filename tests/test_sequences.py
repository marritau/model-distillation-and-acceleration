import numpy as np
import pandas as pd

from src.data.sequences import build_sequence_store, evaluation_case


def test_temporal_order_and_leave_two_out():
    frame = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 1],
            "video_id": [4, 2, 1, 3, 0],
            "timestamp": [50, 20, 10, 40, 30],
        }
    )
    store = build_sequence_store(frame, min_history=5)
    assert store.sequence(0).tolist() == [2, 3, 1, 4, 5]
    validation_history, validation_target, validation_known = evaluation_case(
        store, 0, "validation", 5
    )
    test_history, test_target, test_known = evaluation_case(store, 0, "test", 5)
    assert validation_history.tolist() == [0, 0, 2, 3, 1]
    assert validation_target == 4
    assert validation_known == {1, 2, 3, 4, 5}
    assert test_history.tolist() == [0, 2, 3, 1, 4]
    assert test_target == 5
    assert test_known == {1, 2, 3, 4, 5}


def test_store_roundtrip(tmp_path):
    frame = pd.DataFrame(
        {"user_id": [0] * 5, "video_id": range(5), "timestamp": range(5)}
    )
    store = build_sequence_store(frame, min_history=5)
    target = tmp_path / "sequences.npz"
    store.save(target)
    loaded = type(store).load(target)
    np.testing.assert_array_equal(store.values, loaded.values)
    np.testing.assert_array_equal(store.offsets, loaded.offsets)


def test_training_negatives_change_by_epoch_without_using_future_items():
    frame = pd.DataFrame(
        {"user_id": [0] * 8, "video_id": range(8), "timestamp": range(8)}
    )
    store = build_sequence_store(frame, min_history=5)
    from src.data.sequences import SASRecTrainDataset

    dataset = SASRecTrainDataset(store, max_len=6, seed=42)
    dataset.set_epoch(0)
    _, _, negatives_epoch_zero = dataset[0]
    dataset.set_epoch(1)
    _, _, negatives_epoch_one = dataset[0]
    assert not np.array_equal(negatives_epoch_zero.numpy(), negatives_epoch_one.numpy())
    train_items = set(store.sequence(0)[:-2].tolist())
    assert all(int(item) not in train_items for item in negatives_epoch_one if item != 0)
