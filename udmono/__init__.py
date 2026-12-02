"""Raw text -> CoNLL-U for Universal Dependencies treebanks: one encoder, one adapter pack per treebank."""
__version__ = "0.1.1.dev0+lemmalower"


def __getattr__(name):  # lazy: `import udmono` does not import torch
    if name in ("Pipeline", "Document"):
        from . import api
        return getattr(api, name)
    raise AttributeError(name)
