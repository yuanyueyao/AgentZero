"""Pin official OOD game ordering before the original seed shuffle."""
import hashlib
import json
from pathlib import Path


def pin_game_order(environment, data_root, order_path):
    root = Path(data_root).resolve()
    path = Path(order_path)
    order = json.loads(path.read_text())
    relative = order['game_files_before_seed_shuffle']
    if order['split'] != 'eval_out_of_distribution' or len(relative) != 134 or len(set(relative)) != 134:
        raise ValueError('Expected all134 original OOD games, without duplicates')
    files = []
    for rel in relative:
        fragment = Path(rel)
        if fragment.is_absolute() or '..' in fragment.parts or fragment.parts[:2] != ('json_2.1.1', 'valid_unseen'):
            raise ValueError('Only official OOD game files may be pinned')
        game = root / fragment
        if not game.resolve().is_relative_to(root) or not game.is_file():
            raise ValueError('Invalid official game path')
        if hashlib.sha256(game.read_bytes()).hexdigest() != order['file_sha256'][rel]:
            raise ValueError('Official game bytes changed: ' + rel)
        files.append(str(game))
    collected = {str(Path(p).resolve()) for p in environment.game_files}
    if collected != {str(Path(p).resolve()) for p in files}:
        raise ValueError('The official collector no longer yields the same134 games')
    environment.game_files = files
    environment.num_games = len(files)
    return dict(games=len(files), order_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                original_official_task_bytes_unchanged=True)
