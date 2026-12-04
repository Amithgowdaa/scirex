# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""Every ``optax.inject_hyperparams`` call in the scripts and docs keeps float32 hyperparameters.

Without ``hyperparam_dtype``, ``inject_hyperparams`` gives the constant
hyperparameters the highest dtype of the parameters. For FNO and GINO that is
complex64, so a real parameter receives a complex update and JAX warns when it is
cast back. ``hyperparam_dtype=jnp.float32`` keeps them real.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FENCE = re.compile(r"^```python\n(.*?)^```", re.M | re.S)


def _missing(source: str) -> list[int]:
    """Line numbers of ``inject_hyperparams(...)`` calls without ``hyperparam_dtype``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        if name == "inject_hyperparams" and not any(
            k.arg == "hyperparam_dtype" for k in node.keywords
        ):
            lines.append(node.lineno)
    return lines


def test_scripts_set_hyperparam_dtype():
    bad = [
        f"{p.relative_to(ROOT)}:{n}"
        for p in sorted((ROOT / "scripts").rglob("*.py"))
        if "inject_hyperparams" in (text := p.read_text())
        for n in _missing(text)
    ]
    assert not bad, "inject_hyperparams without hyperparam_dtype:\n" + "\n".join(bad)


def test_docs_set_hyperparam_dtype():
    bad = []
    for p in sorted((ROOT / "doc").rglob("*.md")):
        text = p.read_text()
        for m in FENCE.finditer(text):
            if "inject_hyperparams" not in m.group(1):
                continue
            offset = text.count("\n", 0, m.start(1))
            bad += [f"{p.relative_to(ROOT)}:{offset + n}" for n in _missing(m.group(1))]
    assert not bad, "inject_hyperparams without hyperparam_dtype:\n" + "\n".join(bad)


def test_check_bites():
    assert _missing(
        "tx = optax.inject_hyperparams(optax.adam)(learning_rate=1e-3)"
    ) == [1]
    assert not _missing(
        "tx = optax.inject_hyperparams(optax.adam, hyperparam_dtype=jnp.float32)(learning_rate=1e-3)"
    )
