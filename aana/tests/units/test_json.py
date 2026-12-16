# ruff: noqa: S101

import json
from pathlib import Path

import meteorjson
import numpy as np
import orjson
import pytest
from pydantic import BaseModel

from aana.utils.json import jsonify


@pytest.mark.parametrize("as_bytes", [False, True])
@pytest.mark.parametrize("explicit_options", [False, True])
def test_jsonify_numpy_and_sorted_keys(as_bytes, explicit_options):
    """Serialize NumPy values and sort nested keys with default or explicit flags."""
    data = {
        "z": np.array([[1, 2], [3, 4]], dtype=np.int64),
        "a": {"z": np.float32(1.5), "a": np.bool_(True)},
    }
    kwargs = {}
    if explicit_options:
        kwargs["option"] = meteorjson.OPT_SERIALIZE_NUMPY | meteorjson.OPT_SORT_KEYS

    result = jsonify(data, as_bytes=as_bytes, **kwargs)

    expected = '{"a":{"a":true,"z":1.5},"z":[[1,2],[3,4]]}'
    assert isinstance(result, bytes if as_bytes else str)
    assert result == (expected.encode() if as_bytes else expected)


def test_jsonify_numpy_without_sorting():
    """An explicit NumPy-only flag preserves dictionary insertion order."""
    result = jsonify(
        {"z": np.array([1, 2]), "a": np.int64(3)},
        option=meteorjson.OPT_SERIALIZE_NUMPY,
    )

    assert result == '{"z":[1,2],"a":3}'


@pytest.mark.parametrize("option", [None, 0, meteorjson.OPT_SORT_KEYS])
def test_jsonify_numpy_requires_option(option):
    """Disabling NumPy serialization rejects arrays instead of changing their type."""
    with pytest.raises(meteorjson.JSONEncodeError):
        jsonify({"array": np.array([1, 2])}, option=option)


@pytest.mark.parametrize("option", [None, 0])
def test_jsonify_without_options(option):
    """Explicitly disabling the default flags preserves insertion order."""
    assert jsonify({"z": 1, "a": 2}, option=option) == '{"z":1,"a":2}'


def test_jsonify_custom_values_with_numpy():
    """The default serializer still handles custom values alongside NumPy arrays."""

    class Payload(BaseModel):
        value: int

    result = jsonify(
        {
            "array": np.array([1.5, 2.5]),
            "model": Payload(value=3),
            "path": Path("images/example.png"),
            "bytes": b"text",
        }
    )

    assert json.loads(result) == {
        "array": [1.5, 2.5],
        "model": {"value": 3},
        "path": "images/example.png",
        "bytes": "text",
    }


def test_jsonify_unsupported_value():
    """Unsupported custom objects raise an encoding error."""
    with pytest.raises(meteorjson.JSONEncodeError):
        jsonify(object())


def test_orjson_compatibility_import():
    """Dependencies importing orjson use MeteorJSON, including its option flags."""
    assert orjson.dumps is meteorjson.dumps
    assert orjson.loads is meteorjson.loads
    result = orjson.dumps(
        {"z": np.array([1, 2]), "a": 3},
        option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_SORT_KEYS,
    )
    assert result == b'{"a":3,"z":[1,2]}'
