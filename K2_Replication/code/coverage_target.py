"""Fixed coverage and checkpoint identity for the K=2 release."""

K = 2
TRAINING_PROTOCOL = f"formal_train_v4_aligned_k{K}"


def validate_required_coverage(value, *, expected=K):
    if type(value) is not int or value != K or value != expected:
        raise ValueError(f"Expected required_coverage={K}, got {value!r}.")
    return value
