# Implementation notes

Stage A attempt 1 stopped before any cue output seal or label read: hashlib rejected the non-contiguous augmented tensor view. Changed only diagnostic hash serialization to explicit C-order bytes. Method, RNG, cues and protocol unchanged. Failed source and generation.log retained. Restarted Stage A from the start with generation_attempt2.log.

The open_clip constructor warning about no pretrained weights is emitted during architecture construction; src2/backbone.py immediately loads the SHA-verified local checkpoint strictly before extraction. It does not indicate random features were used.
