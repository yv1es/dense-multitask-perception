from dense_perception import train


def test_train_wiring_on_random_tensors(tmp_path):
    trainer = train.main(["configs/smoke.yaml", f"trainer.out_dir={tmp_path}"])
    assert trainer.state.finished
