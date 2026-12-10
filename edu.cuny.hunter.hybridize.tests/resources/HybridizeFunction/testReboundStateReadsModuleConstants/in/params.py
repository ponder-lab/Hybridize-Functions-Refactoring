# Constants bound once, at this module's top level, as MusicTransformer's `params.py` binds them.
RANGE_NOTE_ON = 128
RANGE_NOTE_OFF = 128
RANGE_VEL = 32
RANGE_TIME_SHIFT = 100

token_sos = RANGE_NOTE_ON + RANGE_NOTE_OFF + RANGE_TIME_SHIFT + RANGE_VEL
token_eos = token_sos + 1
pad_token = token_eos + 1
