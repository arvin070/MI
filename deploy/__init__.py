"""Stage 4: frozen G2 export and deployment-equivalence validation.

Nothing here trains, tunes or modifies a model. The package exists to answer one
question: does a deployment implementation of the G2 pipeline produce the same
numbers as the research implementation that was evaluated in Stages 1-3?

Two halves have to match, and they fail differently:

* the **model graph**, checked by running the exported ONNX against PyTorch on
  identical inputs;
* the **preprocessing**, checked by running a streaming, ring-buffer
  implementation -- the kind an Android client would write -- against the
  pandas/segment-wise research path.

The second is the larger risk. The research features are exponentially weighted
statistics computed over a whole segment with pandas; on device they have to be
maintained incrementally, sample by sample, and a small recursion difference
silently shifts every channel.
"""

from .manifest import FrozenManifest, build_manifest, sha256_file
from .preprocess import StreamingPreprocessor, FEATURE_ORDER, FeatureSpec

__all__ = ["FrozenManifest", "build_manifest", "sha256_file",
           "StreamingPreprocessor", "FEATURE_ORDER", "FeatureSpec"]
