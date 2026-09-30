"""16-bit mixed hyperparameter search space for QubitTune."""

import math


# ---------------------------------------------------------
# 16-bit representation
#
# Bits 0-3   : learning rate
# Bits 4-5   : batch size
# Bits 6-7   : optimizer
# Bits 8-9   : dropout
# Bits 10-11 : weight decay
# Bits 12-13 : network depth
# Bits 14-15 : network width
# ---------------------------------------------------------

BIT_WIDTHS = (
    4,  # learning rate
    2,  # batch size
    2,  # optimizer
    2,  # dropout
    2,  # weight decay
    2,  # depth
    2,  # width
)

TOTAL_BITS = sum(BIT_WIDTHS)


BATCH_SIZES = (32, 64, 128, 256)

OPTIMIZERS = (
    "Adam",
    "SGD",
    "RMSprop",
    "AdamW",
)

DROPOUT_VALUES = (
    0.0,
    0.1,
    0.25,
    0.5,
)

WEIGHT_DECAY_VALUES = (
    0.0,
    1e-5,
    1e-4,
    1e-3,
)

DEPTH_VALUES = (
    2,
    3,
    4,
    5,
)

WIDTH_VALUES = (
    32,
    64,
    128,
    256,
)


def _read_integer(bits, start, width):
    """Convert a section of binary bits into an integer."""

    value = 0

    for bit in bits[start:start + width]:
        value = (value << 1) | int(bit)

    return value


def decode(bits):
    """
    Decode a 16-bit chromosome into hyperparameters.
    """

    if len(bits) != TOTAL_BITS:
        raise ValueError(
            f"Expected {TOTAL_BITS} bits, received {len(bits)}"
        )

    # -----------------------------------------------------
    # Extract integer codes from the chromosome
    # -----------------------------------------------------

    lr_code = _read_integer(bits, 0, 4)

    batch_code = _read_integer(bits, 4, 2)

    optimizer_code = _read_integer(bits, 6, 2)

    dropout_code = _read_integer(bits, 8, 2)

    weight_decay_code = _read_integer(bits, 10, 2)

    depth_code = _read_integer(bits, 12, 2)

    width_code = _read_integer(bits, 14, 2)

    # -----------------------------------------------------
    # Learning rate
    #
    # Log scale:
    # 1e-4 -> 1e-2
    # -----------------------------------------------------

    log_lr = -4.0 + (lr_code / 15.0) * 2.0

    learning_rate = 10 ** log_lr

    # -----------------------------------------------------
    # Decode categorical/integer parameters
    # -----------------------------------------------------

    batch_size = BATCH_SIZES[batch_code]

    optimizer = OPTIMIZERS[optimizer_code]

    dropout = DROPOUT_VALUES[dropout_code]

    weight_decay = WEIGHT_DECAY_VALUES[weight_decay_code]

    depth = DEPTH_VALUES[depth_code]

    width = WIDTH_VALUES[width_code]

    return {
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "optimizer": optimizer,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "depth": depth,
        "width": width,
    }