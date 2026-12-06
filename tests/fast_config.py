"""A small, fast variant of configs/default.yaml for end-to-end model tests."""

from pathlib import Path

from ctrp.config import Config, load_config

REPLACEMENTS = {
    "logreg_c_grid: [0.001, 0.003, 0.01, 0.1, 1.0]": "logreg_c_grid: [0.1, 1.0]",
    "lgbm_n_iter: 20": "lgbm_n_iter: 3",
    "bootstrap_samples: 500": "bootstrap_samples: 50",
    "text_svd_components: 50": "text_svd_components: 5",
    "tfidf_min_df: 5": "tfidf_min_df: 1",
}


def write_fast_config(tmp_path: Path) -> Path:
    text = Path("configs/default.yaml").read_text()
    for old, new in REPLACEMENTS.items():
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / "fast.yaml"
    path.write_text(text)
    return path


def fast_config(tmp_path: Path) -> Config:
    return load_config(write_fast_config(tmp_path))
