from unittest.mock import patch

from graphgym import checkpoint


def test_checkpoint_discovery(tmp_path):
    for name in ['2.ckpt', '10.ckpt', '20.backup.ckpt', 'last.ckpt', '03.ckpt']:
        (tmp_path / name).touch()
    (tmp_path / '30.ckpt').mkdir()

    with patch.object(checkpoint, 'get_ckpt_dir', return_value=str(tmp_path)):
        assert checkpoint.get_ckpt_epochs() == [2, 10]
        assert checkpoint.get_ckpt_epoch(-1) == 10
