"""StoikovKV inference subsystem — independently deployable service (spec 2.2).

This package is an *adapter and supervisor* around the protected ``stoikov_kv``
implementation. It imports ``stoikov_kv`` through its public API only:

* ``stoikov_kv.StoikovInferenceEngine.from_pretrained``
* ``stoikov_kv.load_or_create_artifacts``
* ``stoikov_kv.load_inkling_model_and_tokenizer``

No file under ``src/stoikov_kv/`` is modified, wrapped by monkey-patching, or
re-implemented here. The adapter adds process lifecycle, bounded queues,
recovery and telemetry around the existing engine.
"""

from .version import __version__

__all__ = ["__version__"]
