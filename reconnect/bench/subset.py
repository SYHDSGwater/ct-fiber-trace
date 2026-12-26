"""Select the same holdout trees in all developmental experiments."""

import hashlib


def available(cube, key):
    return (
        int.from_bytes(
            hashlib.sha256(("flux/reserve/" + cube + "/" + key).encode()).digest()[:2], "little"
        )
        % 6
        != 0
    )
