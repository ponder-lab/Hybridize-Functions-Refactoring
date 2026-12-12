import config


def scale(x):
    return x * config.factor


def shift(x):
    return x + config.offset


def widen(x):
    return x * config.margin
